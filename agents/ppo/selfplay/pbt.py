"""Population-based training (Jaderberg et al. 2017) over the policies of a multi-policy run.

Each policy is a `Member` with its own genes (a subset of PPOParams plus ghost_history_prob,
cfg.pbt.genes). Every cfg.pbt.interval updates train.py scores the members (`population_fitness`)
and calls `pbt_step`:

    exploit  the bottom cfg.pbt.truncation share (by fitness) copies the weights, the optimizer
             state and the genes of a random member from the top share
    explore  each copied gene is multiplied by a random choice of cfg.pbt.perturb_factors and
             clipped to cfg.pbt.bounds

With cfg.pbt.exploiter the last policy is an exploiter: it trains only against the current
leader's ghosts, its fitness is its game win rate against the leader, and it never takes part in
truncation; when its fitness did not improve since the last step it re-perturbs its own genes.

A member's lineage is the list of events that made its current weights and genes (init, exploit,
explore), inherited from the donor on exploit. Members are saved in the checkpoints (to_dict) and
restored on resume; the randomness of each step comes from `step_rng(seed, update)`, so a resumed
run makes the same choices without saved RNG state.
"""

import copy
import dataclasses
import math
import random
from dataclasses import dataclass, field

from ..config import PBT_GENES, PBT_PPO_GENES, ExperimentConfig, PBTConfig, PPOParams


@dataclass
class Member:
    index: int                      # the policy id
    genes: dict[str, float]
    lineage: list[dict] = field(default_factory=list)
    fitness: float | None = None    # at the last PBT step
    exploiter: bool = False

    def ppo_params(self, base: PPOParams) -> PPOParams:
        return dataclasses.replace(base, **{g: v for g, v in self.genes.items() if g in PBT_PPO_GENES})

    def history_prob(self, default: float) -> float:
        return self.genes.get("ghost_history_prob", default)

    @property
    def parent(self) -> int:
        """The member whose weights this one last copied (-1: never)."""
        for e in reversed(self.lineage):
            if e["event"] == "exploit":
                return int(e["from"])
        return -1

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Member":
        return cls(int(d["index"]), {k: float(v) for k, v in d["genes"].items()}, list(d.get("lineage", [])),
                   d.get("fitness"), bool(d.get("exploiter", False)))


def n_members(pbt: PBTConfig) -> int:
    """Policies a PBT run trains: the population, plus the exploiter."""
    return pbt.population + int(pbt.exploiter)


def validate(cfg: ExperimentConfig) -> None:
    """Refuse a PBT config that can't run. Raises ValueError."""
    pbt = cfg.pbt
    if cfg.selfplay.opponent != "ghosts":
        raise ValueError("pbt.enabled needs selfplay.opponent='ghosts' (members are ranked by playing each other)")
    if pbt.population < 2:
        raise ValueError(f"pbt.population must be >= 2, not {pbt.population}")
    if cfg.selfplay.n_policies not in (1, n_members(pbt)):
        raise ValueError(f"selfplay.n_policies={cfg.selfplay.n_policies} but PBT trains pbt.population"
                         f"{' + 1 exploiter' if pbt.exploiter else ''} = {n_members(pbt)} policies; "
                         "leave n_policies at 1 or set it to that")
    if pbt.interval < 1:
        raise ValueError(f"pbt.interval must be >= 1, not {pbt.interval}")
    if not 0 < pbt.truncation <= 0.5:
        raise ValueError(f"pbt.truncation must be in (0, 0.5], not {pbt.truncation}")
    if not pbt.perturb_factors or any(f <= 0 for f in pbt.perturb_factors):
        raise ValueError(f"pbt.perturb_factors must be positive, got {pbt.perturb_factors}")
    if unknown := [g for g in pbt.genes if g not in PBT_GENES]:
        raise ValueError(f"pbt.genes: {unknown} can't evolve (choose from {PBT_GENES})")
    for g in pbt.genes:
        b = pbt.bounds.get(g)
        if b is None or len(b) != 2 or not 0 < b[0] <= b[1]:
            raise ValueError(f"pbt.bounds.{g} must be [low, high] with 0 < low <= high, got {b}")


def config_genes(cfg: ExperimentConfig) -> dict[str, float]:
    """The evolved genes' values in the config: the starting point."""
    return {g: float(getattr(cfg.ppo if g in PBT_PPO_GENES else cfg.selfplay, g)) for g in cfg.pbt.genes}


def step_rng(seed: int, update: int) -> random.Random:
    """The randomness of the PBT step at `update` (or of the initial genes, update -1)."""
    return random.Random(seed * 1_000_003 + update)


def perturb(genes: dict[str, float], pbt: PBTConfig, rng: random.Random) -> dict[str, float]:
    """Each gene times a random choice of pbt.perturb_factors, clipped to pbt.bounds."""
    out = {}
    for g, v in genes.items():
        lo, hi = pbt.bounds[g]
        out[g] = min(hi, max(lo, v * rng.choice(pbt.perturb_factors)))
    return out


def init_members(cfg: ExperimentConfig) -> list[Member]:
    """Member 0 starts from the config's genes, the others (and the exploiter) from one perturbation of them."""
    base, rng = config_genes(cfg), step_rng(cfg.run.seed, -1)
    members = []
    for i in range(n_members(cfg.pbt)):
        genes = base if i == 0 else perturb(base, cfg.pbt, rng)
        members.append(Member(i, dict(genes), [{"update": -1, "event": "init", "genes": dict(genes)}],
                              exploiter=cfg.pbt.exploiter and i == cfg.pbt.population))
    return members


def truncation(fitness: dict[int, float], frac: float) -> tuple[list[int], list[int]]:
    """(bottom, top) member ids: the worst and the best max(1, floor(n * frac)) by fitness (ties:
    the lower id ranks higher). NaN fitness ranks last."""
    n = len(fitness)
    k = min(max(1, int(n * frac)), n // 2)
    key = lambda i: (-math.inf if math.isnan(fitness[i]) else fitness[i], -i)  # noqa: E731
    ranked = sorted(fitness, key=key)  # worst first
    return ranked[:k], ranked[-k:][::-1]


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def apply_genes(member: Member, optimizer) -> None:
    """Put the member's lr into its optimizer (the other genes are read when they are used)."""
    if "lr" in member.genes and optimizer is not None:
        set_lr(optimizer, member.genes["lr"])


def exploit(dst: Member, src: Member, models: list, optimizers: list, update: int, pbt: PBTConfig,
            rng: random.Random) -> dict:
    """dst takes src's weights, optimizer state and lineage, then perturbs src's genes. Returns the event."""
    models[dst.index].load_state_dict(copy.deepcopy(models[src.index].state_dict()))
    if optimizers[src.index] is not None:
        optimizers[dst.index].load_state_dict(copy.deepcopy(optimizers[src.index].state_dict()))
    old = dict(dst.genes)
    dst.genes = perturb(src.genes, pbt, rng)
    event = {"update": update, "event": "exploit", "member": dst.index, "from": src.index,
             "old_genes": old, "genes": dict(dst.genes)}
    dst.lineage = copy.deepcopy(src.lineage) + [{k: v for k, v in event.items() if k != "old_genes"}]
    apply_genes(dst, optimizers[dst.index])
    return event


def explore(member: Member, optimizer, update: int, pbt: PBTConfig, rng: random.Random) -> dict:
    """Perturb the member's own genes (weights kept). Returns the event."""
    old = dict(member.genes)
    member.genes = perturb(member.genes, pbt, rng)
    event = {"update": update, "event": "explore", "member": member.index, "old_genes": old,
             "genes": dict(member.genes)}
    member.lineage.append({k: v for k, v in event.items() if k != "old_genes"})
    apply_genes(member, optimizer)
    return event


def pbt_step(members: list[Member], fitness: dict[int, float], models: list, optimizers: list, update: int,
             cfg: ExperimentConfig) -> list[dict]:
    """One exploit/explore step given every member's fitness. Returns the events (also in lineages)."""
    rng = step_rng(cfg.run.seed, update)
    mains = {m.index: fitness[m.index] for m in members if not m.exploiter}
    bottom, top = truncation(mains, cfg.pbt.truncation)
    events = [exploit(members[i], members[rng.choice(top)], models, optimizers, update, cfg.pbt, rng)
              for i in bottom]
    for m in members:
        if m.exploiter:
            prev, now = m.fitness, fitness[m.index]
            if prev is not None and not now > prev:
                events.append(explore(m, optimizers[m.index], update, cfg.pbt, rng))
        m.fitness = fitness[m.index]
    return events

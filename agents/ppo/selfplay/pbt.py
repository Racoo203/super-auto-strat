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
    if cfg.run.n_envs < n_members(pbt):
        raise ValueError(f"run.n_envs={cfg.run.n_envs} gives fewer seats than PBT's {n_members(pbt)} policies")
    if pbt.interval < 1:
        raise ValueError(f"pbt.interval must be >= 1, not {pbt.interval}")
    if not 0 < pbt.truncation <= 0.5:
        raise ValueError(f"pbt.truncation must be in (0, 0.5], not {pbt.truncation}")
    if not pbt.perturb_factors or any(f <= 0 for f in pbt.perturb_factors):
        raise ValueError(f"pbt.perturb_factors must be positive, got {pbt.perturb_factors}")
    if unknown := [g for g in pbt.genes if g not in PBT_GENES]:
        raise ValueError(f"pbt.genes: {unknown} can't evolve (choose from {PBT_GENES})")
    ignored = {"ppo": (), "a2c": ("clip_eps",), "reinforce": ("clip_eps", "gae_lambda")}[cfg.ppo.algo]
    if unused := [g for g in pbt.genes if g in ignored]:
        raise ValueError(f"pbt.genes: {unused} have no effect with ppo.algo={cfg.ppo.algo!r}; remove them")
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


# --- fitness -------------------------------------------------------------------------------------
# TrueSkill's conservative skill mu - 3 sigma starts at 0 (25 - 3 * 25/3) and a strong player sits
# around 25..40; dividing by 50 puts it on roughly the 0..1 scale of a win rate.
TS_SCALE = 50.0


def combine_fitness(bench_win_rate: float | None, ts_conservative: float, weight: float) -> float:
    """Benchmark game win rate (0 without a benchmark) + weight * (mu - 3 sigma) / TS_SCALE."""
    return (0.0 if bench_win_rate is None else bench_win_rate) + weight * ts_conservative / TS_SCALE


def player_id(index: int) -> str:
    return f"p{index}"


def population_fitness(models: list, members: list[Member], cfg: ExperimentConfig, bench_pool=None,
                       env_kwargs: dict | None = None) -> dict:
    """Score every member. Returns {"fitness": {i: f}, "parts": {i: {...}}, "leader": i}.

    Main members: the benchmark game win rate (cfg.pbt.bench_episodes games, if bench_pool) plus
    the TrueSkill of a round robin among them: each member's ghosts (h2h_ghosts, cfg.pbt.h2h_episodes
    games), then every ordered pair (a against b's ghosts, scored 1 / 0.5 / 0 per game as in the
    league). A fresh TrueSkill each step: ratings describe the current weights only.
    The exploiter: its game win rate against the leader's ghosts (the best main member)."""
    from ..evaluation.benchmark import evaluate_benchmark  # lazy, as in train.py
    from ..evaluation.evaluate import h2h_ghosts, head_to_head
    from ..evaluation.league import game_outcome
    from ..evaluation.ratings import MatchResult, TrueSkill

    pbt, env_kwargs = cfg.pbt, env_kwargs or {}
    kw = dict(seed=cfg.run.seed, greedy=cfg.eval.greedy, env_kwargs=env_kwargs)
    mains = [m.index for m in members if not m.exploiter]
    pools = {b: h2h_ghosts(models[b], pbt.h2h_episodes, **kw) for b in mains}
    results = []
    for a in mains:
        for b in mains:
            if a != b:
                recs = head_to_head(models[a], None, pbt.h2h_episodes, pool=pools[b], **kw)
                results += [MatchResult(player_id(a), player_id(b), game_outcome(r.won, r.truncated)) for r in recs]
    ts = TrueSkill().rate_all(results)

    parts: dict[int, dict] = {}
    for i in mains:
        bench = None
        if bench_pool is not None:
            metrics, _ = evaluate_benchmark(models[i], bench_pool, pbt.bench_episodes, greedy=cfg.eval.greedy,
                                            env_kwargs=env_kwargs)
            bench = metrics["eval/bench/win_rate"]
        mu, sigma = ts.get(player_id(i))
        parts[i] = {"bench_win_rate": bench, "ts_mu": mu, "ts_sigma": sigma, "ts_conservative": mu - 3 * sigma}
        parts[i]["fitness"] = combine_fitness(bench, mu - 3 * sigma, pbt.trueskill_weight)
    leader = max(mains, key=lambda i: (parts[i]["fitness"], -i))
    for m in members:
        if m.exploiter:
            recs = head_to_head(models[m.index], None, pbt.h2h_episodes, pool=pools[leader], **kw)
            win = sum(r.won for r in recs) / len(recs) if recs else math.nan
            parts[m.index] = {"vs_leader_win_rate": win, "fitness": win}
    return {"fitness": {i: p["fitness"] for i, p in parts.items()}, "parts": parts, "leader": leader}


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

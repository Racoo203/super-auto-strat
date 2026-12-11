"""Self-play glue between the vector env and the ghost pool (sap/ghosts.py).

Once per update, after the rollout:

    harvest(envs, seat_policy, pool, rng)       # teams that fought -> ghosts, tagged by policy
    push_opponents(envs, seat_policy, pool, cfg.selfplay)  # every seat now fights ghosts from the new pool

Each seat is an ordinary single-agent SapEnv, so nobody waits for anybody: opponents are at most
one update old, and older policies stay in the pool's history reservoir at no extra cost.
Traffic is two vector-env calls per update (the pool is pickled once per env process).
"""

import random
from pathlib import Path

import numpy as np

from sap.ghosts import IMPORTED_SOURCE, RANDOM_SOURCE, Ghost, GhostOpponent, GhostPool

from ..config import SelfPlayConfig


def make_pool(sp: SelfPlayConfig) -> GhostPool:
    return GhostPool(sp.ghost_recent, sp.ghost_history)


def ghost_file(path: str | Path) -> Path:
    """A saved pool: the file itself, or a run directory's ghosts/latest.jsonl."""
    path = Path(path)
    if path.is_dir():
        path = path / "ghosts" / "latest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no saved ghost pool at {path}")
    return path


def import_ghosts(pool: GhostPool, paths, rng: random.Random, allow_engine_mismatch: bool = False) -> int:
    """Load every saved pool in `paths` (files or run dirs) into `pool` as frozen ghosts. Refuses
    pools from a different engine unless allow_engine_mismatch (sap.version.check_engine)."""
    return sum(pool.import_frozen(ghost_file(p), rng, allow_engine_mismatch=allow_engine_mismatch) for p in paths)


def harvest(envs, seat_policy: np.ndarray, pool: GhostPool, rng: random.Random) -> int:
    """Move every env's fought teams into `pool`, tagged with the seat's policy id. Returns how many."""
    per_env = envs.call("pop_snapshots")
    ghosts = [Ghost(team, rnd, int(seat_policy[i])) for i, snaps in enumerate(per_env) for rnd, team in snaps]
    return pool.add(ghosts, rng)


def opponent_sources(policy: int, n_policies: int, opponents: str) -> set[int] | None:
    """Whose ghosts a seat of `policy` may fight (None = anyone). Imported (frozen) ghosts are
    always allowed: they belong to no policy of this run."""
    if n_policies == 1 or opponents == "all":
        return None
    if opponents == "others":
        return set(range(n_policies)) - {policy} | {IMPORTED_SOURCE}
    raise ValueError(f"opponents must be 'others' or 'all', not {opponents!r}")


def push_opponents(envs, seat_policy: np.ndarray, pool: GhostPool, sp: SelfPlayConfig, table=None,
                   per_policy: dict[int, dict] | None = None) -> None:
    """Give every seat a GhostOpponent over the current pool (falls back to random teams while
    the pool has nothing for a round). With sp.sampling="pfsp", each seat also gets its policy's
    win rates from `table` (a pfsp.WinRateTable; None = no battles seen yet, the prior everywhere).

    per_policy {policy: {"history_prob": float, "sources": set}} overrides sp.ghost_history_prob
    and opponent_sources for that policy's seats (PBT: per-member genes, the exploiter)."""
    n_policies = int(seat_policy.max()) + 1
    rates = {p: table.rates_for(p) if table is not None else {} for p in range(n_policies)}
    per_policy = per_policy or {}

    def opponent(p: int) -> GhostOpponent:
        over = per_policy.get(p, {})
        sources = over["sources"] if "sources" in over else opponent_sources(p, n_policies, sp.opponents)
        return GhostOpponent(
            pool, sources,
            history_prob=over.get("history_prob", sp.ghost_history_prob), random_prob=sp.random_opponent_prob,
            frozen_prob=sp.ghost_frozen_prob if pool.count("frozen") else 0.0,
            sampling=sp.sampling, win_rates=rates[p] if sp.sampling == "pfsp" else None,
            pfsp_power=sp.pfsp_power,
        )

    envs.set_attr("opponent_fn", [opponent(int(p)) for p in seat_policy])


def random_opponent_fraction(sources: list[int]) -> float:
    """Share of battles fought against random teams instead of ghosts (from info["opponent_source"])."""
    return float(np.mean([s == RANDOM_SOURCE for s in sources])) if sources else float("nan")

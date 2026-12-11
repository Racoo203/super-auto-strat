"""Prioritised fictitious self-play (PFSP): who each policy struggles against, and how spread out
its opponent sampling is.

    table = WinRateTable(ema=0.05)
    table.update_battles(tracker.pop_battles(), policies.seat_policy)  # after every rollout
    table.rates_for(0)  # {"r1-4": {1: 0.62, -2: 0.40}, ...}: policy 0's win rate per round bucket and source

The table holds a running win rate (exponential moving average over battles; win 1, draw 0.5,
loss 0) per (policy, ghost source, round bucket). push_opponents hands each seat's GhostOpponent
its policy's rates; with selfplay.sampling="pfsp", GhostPool.sample then weights each candidate
source by (1 - rate)^pfsp_power (sap/ghosts.py). Battles against random teams are not counted.

The rates live in the main process and travel to the env workers inside the GhostOpponents, once
per update, like the pool itself. train.py saves them next to the pool (ghosts/pfsp.json).
"""

import json
import math
from pathlib import Path

import numpy as np

from sap.ghosts import PFSP_PRIOR, RANDOM_SOURCE, ROUND_BUCKETS, GhostPool, pfsp_probs, round_bucket

from ..config import SelfPlayConfig
from .pool import opponent_sources

PFSP_FILE = "pfsp.json"  # the table's file in a run's ghosts/ directory
OUTCOME_SCORE ={"win": 1.0, "draw": 0.5, "loss": 0.0}
LIVE_GROUPS = ("recent", "history")  # where policies' own ghosts live; frozen imports are all one source


class WinRateTable:
    """Running win rate per (policy, opponent source, round bucket); PFSP_PRIOR until a battle is seen."""

    def __init__(self, ema: float = 0.05, prior: float = PFSP_PRIOR):
        if not 0 < ema <= 1:
            raise ValueError(f"pfsp_ema must be in (0, 1], got {ema}")
        self.ema = ema
        self.prior = prior
        self.rates: dict[tuple[int, int, str], float] = {}

    def update(self, policy: int, source: int, round_: int, outcome: str) -> bool:
        """Move one rate toward this battle's score. Returns False (nothing counted) for random
        teams and unknown outcomes."""
        if source == RANDOM_SOURCE or outcome not in OUTCOME_SCORE:
            return False
        key = (int(policy), int(source), round_bucket(round_))
        rate = self.rates.get(key, self.prior)
        self.rates[key] = rate + self.ema * (OUTCOME_SCORE[outcome] - rate)
        return True

    def update_battles(self, battles, seat_policy) -> int:
        """Count every Battle (agents/ppo/core/tracking.py) for its seat's policy. Returns how many."""
        return sum(self.update(int(seat_policy[b.env]), b.source, b.round, b.outcome) for b in battles)

    def rates_for(self, policy: int) -> dict[str, dict[int, float]]:
        """{round bucket: {source: win rate}} for one policy: what its GhostOpponents sample with."""
        out: dict[str, dict[int, float]] = {}
        for (p, source, bucket), rate in self.rates.items():
            if p == policy:
                out.setdefault(bucket, {})[source] = rate
        return out

    # --- persistence (ghosts/pfsp.json) --------------------------------------------------
    def to_dict(self) -> dict:
        return {"ema": self.ema, "prior": self.prior,
                "rates": [[p, s, b, r] for (p, s, b), r in sorted(self.rates.items())]}

    @classmethod
    def from_dict(cls, d: dict, ema: float | None = None) -> "WinRateTable":
        """`ema` (the current config's) wins over the saved one."""
        table = cls(ema if ema is not None else d["ema"], d.get("prior", PFSP_PRIOR))
        table.rates = {(int(p), int(s), str(b)): float(r) for p, s, b, r in d["rates"]}
        return table

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path, ema: float | None = None) -> "WinRateTable":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), ema)


def source_probs(pool: GhostPool, policy: int, n_policies: int, sp: SelfPlayConfig, bucket: str,
                 table: WinRateTable | None = None) -> dict[int, float]:
    """Chance that a battle of `policy` in round bucket `bucket` meets each live source (recent +
    history ghosts of that bucket's rounds it may fight). Uniform sampling: in proportion to each
    source's ghosts. PFSP: pfsp_probs over the sources present, with the policy's rates."""
    allowed = opponent_sources(policy, n_policies, sp.opponents)
    lo, hi = next((lo, hi) for label, lo, hi in ROUND_BUCKETS if label == bucket)
    counts: dict[int, int] = {}
    for _, g in pool.ghosts(LIVE_GROUPS):
        if g.round >= lo and (hi is None or g.round <= hi) and (allowed is None or g.source in allowed):
            counts[g.source] = counts.get(g.source, 0) + 1
    if sp.sampling == "pfsp":
        rates = (table.rates_for(policy) if table else {}).get(bucket, {})
        return pfsp_probs(counts, rates, sp.pfsp_power)
    total = sum(counts.values())
    return {s: n / total for s, n in counts.items()}


def pfsp_entropy(pool: GhostPool, table: WinRateTable | None, n_policies: int, sp: SelfPlayConfig) -> float:
    """ghosts/pfsp_entropy: Shannon entropy (nats) of the opponent-source distribution
    (source_probs), averaged over policies and the round buckets that have live ghosts. 0 = always
    the same source; log(n) = n sources met equally often. NaN if no bucket has ghosts."""
    hs = []
    for p in range(n_policies):
        for bucket, _, _ in ROUND_BUCKETS:
            probs = [x for x in source_probs(pool, p, n_policies, sp, bucket, table).values() if x > 0]
            if probs:
                hs.append(-sum(x * math.log(x) for x in probs))
    return float(np.mean(hs)) if hs else float("nan")

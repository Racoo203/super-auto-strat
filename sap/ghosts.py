"""Ghost opponents: snapshots of teams other players built, fought asynchronously.

As in Super Auto Pets, a player never waits for anyone: at round r it fights a *ghost*, a frozen
copy of a team some player had at round r. Players (and the policies driving them) only interact
through the pool of ghosts, so any number of them can play in parallel.

    pool = GhostPool()
    pool.add([Ghost(team, round=3, source=0)], rng)        # source = id of the policy that built it
    env = SapEnv(opponent_fn=GhostOpponent(pool, sources={1}))  # fight only policy 1's teams

Each round keeps three groups of ghosts:
    recent   the newest ones (FIFO)
    history  a uniform reservoir of everything pushed out of `recent` (a league of past policies)
    frozen   ghosts imported from another run (`add(..., frozen=True)`), never evicted

Within the chosen group a ghost is drawn uniformly (sampling="uniform", the default) or, with
sampling="pfsp" (prioritised fictitious self-play), by source: each source weighted by
(1 - the player's win rate against it)^p, so a player meets the opponents it struggles with more.

`save(path)` / `GhostPool.load(path)` write and read the pool as JSON lines (sap/serialize.py), so
a run can resume with its opponents and a new run can start against an older run's teams.
Saved headers carry the engine version and fingerprint (sap/version.py); `load` and
`import_frozen` refuse a pool from a different engine unless allow_engine_mismatch=True.

Pure data: no RL dependencies, and everything pickles (vector envs ship the pool to subprocesses).
"""

import json
import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sap.serialize import team_from_dict, team_to_dict
from sap.team import Team
from sap.version import check_engine, engine_stamp

RANDOM_SOURCE = -1  # `GhostOpponent.last_source` when it fell back to a random team
IMPORTED_SOURCE = -2  # ghosts loaded as frozen from another run (`--ghosts-from`)
FORMAT_VERSION = 1
GROUPS = ("recent", "history", "frozen")
# Rounds grouped by stage of the game: (label, first round, last round or None = no upper bound).
# Shared by the benchmark's per-bucket win rates and PFSP's per-bucket win-rate table.
ROUND_BUCKETS = (("r1-4", 1, 4), ("r5-8", 5, 8), ("r9+", 9, None))


def round_bucket(round_: int) -> str:
    """The ROUND_BUCKETS label a round falls in (rounds below 1 count as the first bucket)."""
    for label, _, hi in ROUND_BUCKETS:
        if hi is None or round_ <= hi:
            return label
    return ROUND_BUCKETS[-1][0]


# --- prioritised fictitious self-play (PFSP) ---------------------------------------------------
SAMPLING_MODES = ("uniform", "pfsp")
PFSP_PRIOR = 0.5  # win rate assumed against a source with no battles yet


def pfsp_weight(win_rate: float, power: float) -> float:
    """(1 - win_rate)^power: opponents the player beats less often are drawn more often."""
    return max(0.0, 1.0 - win_rate) ** power


def pfsp_probs(sources, win_rates: dict[int, float], power: float) -> dict[int, float]:
    """Chance of picking each source under PFSP (uniform if every weight is 0). {} if no sources."""
    sources = sorted(set(sources))
    if not sources:
        return {}
    w = [pfsp_weight(win_rates.get(s, PFSP_PRIOR), power) for s in sources]
    total = sum(w)
    if total <= 0:
        return {s: 1.0 / len(sources) for s in sources}
    return {s: x / total for s, x in zip(sources, w)}


def _pfsp_choice(found: list["Ghost"], rng: random.Random, win_rates: dict[int, float], power: float) -> "Ghost":
    by_source: dict[int, list[Ghost]] = {}
    for g in found:
        by_source.setdefault(g.source, []).append(g)
    probs = pfsp_probs(by_source, win_rates, power)
    source = rng.choices(list(probs), weights=list(probs.values()))[0]
    return rng.choice(by_source[source])


@dataclass
class Ghost:
    team: Team
    round: int
    source: int = 0  # who built it (a policy id)


class _RoundBucket:
    """Ghosts of one round: the most recent ones (FIFO), a uniform reservoir of older ones, and
    frozen imports."""

    def __init__(self, recent: int, history: int):
        self.recent: deque[Ghost] = deque(maxlen=recent)
        self.history: list[Ghost] = []
        self.frozen: list[Ghost] = []
        self.history_size = history
        self.evicted = 0  # ghosts pushed out of `recent` so far (reservoir sampling count)

    def __setstate__(self, state):  # pools pickled before `frozen` existed
        self.__dict__.update(state)
        self.__dict__.setdefault("frozen", [])

    def add(self, ghost: Ghost, rng: random.Random) -> None:
        if len(self.recent) == self.recent.maxlen and self.history_size:
            self._keep_old(self.recent[0], rng)
        self.recent.append(ghost)

    def _keep_old(self, ghost: Ghost, rng: random.Random) -> None:
        self.evicted += 1
        if len(self.history) < self.history_size:
            self.history.append(ghost)
        else:
            j = rng.randrange(self.evicted)
            if j < self.history_size:
                self.history[j] = ghost

    def group(self, name: str) -> list[Ghost]:
        return list(getattr(self, name))

    def candidates(self, sources: set[int] | None, group: str) -> list[Ghost]:
        return [g for g in getattr(self, group) if sources is None or g.source in sources]


class GhostPool:
    """Ghosts keyed by round. Per round: `recent` newest ghosts + `history` older ones (reservoir)
    + frozen imports."""

    def __init__(self, recent_per_round: int = 32, history_per_round: int = 64):
        self.recent_per_round = recent_per_round
        self.history_per_round = history_per_round
        self.rounds: dict[int, _RoundBucket] = {}

    def _bucket(self, round_: int) -> _RoundBucket:
        bucket = self.rounds.get(round_)
        if bucket is None:
            bucket = self.rounds[round_] = _RoundBucket(self.recent_per_round, self.history_per_round)
        return bucket

    def add(self, ghosts: Iterable[Ghost], rng: random.Random, frozen: bool = False) -> int:
        """Store copies of `ghosts` (empty teams are skipped: they'd be a free win). Returns how many.
        frozen=True: keep them in the round's frozen group (never evicted)."""
        n = 0
        for g in ghosts:
            if not len(g.team):
                continue
            team = Team(f"Ghost p{g.source} r{g.round}", [p.copy() for p in g.team], g.team.max_size)
            ghost = Ghost(team, g.round, g.source)
            if frozen:
                self._bucket(g.round).frozen.append(ghost)
            else:
                self._bucket(g.round).add(ghost, rng)
            n += 1
        return n

    def sample(
        self,
        round: int,
        rng: random.Random,
        sources: set[int] | None = None,
        history_prob: float = 0.0,
        frozen_prob: float = 0.0,
        sampling: str = "uniform",
        win_rates: dict[int, float] | None = None,
        pfsp_power: float = 2.0,
    ) -> Ghost | None:
        """A ghost from `round` (else the nearest earlier round that has one), built by one of
        `sources` (None = anyone). With probability `frozen_prob` it comes from the frozen imports,
        else with probability `history_prob` from the older reservoir, else from the recent ones;
        when the preferred group has no match the others are tried. None if nothing matches.

        sampling="uniform": every matching ghost of the chosen group is equally likely.
        sampling="pfsp" (prioritised fictitious self-play): within the chosen group, pick a source
        with weight pfsp_weight(win_rates[source], pfsp_power), then a ghost of that source
        uniformly. `win_rates` maps source -> the player's win rate against it (missing: PFSP_PRIOR)."""
        if sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}, not {sampling!r}")
        u = rng.random() if (history_prob > 0 or frozen_prob > 0) else 1.0
        if u < frozen_prob:
            order = ("frozen", "recent", "history")
        elif u < frozen_prob + history_prob:
            order = ("history", "recent", "frozen")
        else:
            order = ("recent", "history", "frozen")
        for r in sorted((r for r in self.rounds if r <= round), reverse=True):
            bucket = self.rounds[r]
            for group in order:
                found = bucket.candidates(sources, group)
                if found:
                    if sampling == "pfsp":
                        return _pfsp_choice(found, rng, win_rates or {}, pfsp_power)
                    return rng.choice(found)
        return None

    def ghosts(self, groups: Iterable[str] = GROUPS) -> Iterable[tuple[str, Ghost]]:
        """(group, ghost) for every ghost, by round."""
        for r in sorted(self.rounds):
            for group in groups:
                for g in self.rounds[r].group(group):
                    yield group, g

    def count(self, group: str) -> int:
        return sum(len(getattr(b, group)) for b in self.rounds.values())

    def __len__(self) -> int:
        return sum(len(b.recent) + len(b.history) + len(b.frozen) for b in self.rounds.values())

    # --- persistence ---------------------------------------------------------------
    def save(self, path: str | Path, **meta) -> Path:
        """Write the pool as JSON lines: a header ({"format", "recent_per_round", ...} + `meta` +
        the engine stamp), then one {"round", "source", "group", "team"} line per ghost. Atomic (temp file + rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            header = {"format": FORMAT_VERSION, "recent_per_round": self.recent_per_round,
                      "history_per_round": self.history_per_round, **meta, **engine_stamp()}
            f.write(json.dumps(header) + "\n")
            for group, g in self.ghosts():
                f.write(json.dumps({"round": g.round, "source": g.source, "group": group,
                                    "team": team_to_dict(g.team)}) + "\n")
        tmp.replace(path)
        return path

    @staticmethod
    def read(path: str | Path) -> tuple[dict, list[tuple[str, Ghost]]]:
        """(header, [(group, ghost), ...]) from a file written by `save`. Doesn't check the engine
        stamp (for inspection); loaders that train on the ghosts call sap.version.check_engine."""
        with open(path, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        if not lines or "format" not in lines[0]:
            raise ValueError(f"{path} is not a saved ghost pool")
        ghosts = [(d["group"], Ghost(team_from_dict(d["team"]), d["round"], d["source"])) for d in lines[1:]]
        return lines[0], ghosts

    @classmethod
    def load(cls, path: str | Path, recent_per_round: int | None = None,
             history_per_round: int | None = None, allow_engine_mismatch: bool = False) -> "GhostPool":
        """Rebuild a saved pool group by group (sizes from the file unless given). Raises
        sap.version.EngineMismatchError if it was saved by a different engine (see check_engine)."""
        header, ghosts = cls.read(path)
        check_engine(header, path, allow_engine_mismatch)
        pool = cls(recent_per_round or header["recent_per_round"], history_per_round or header["history_per_round"])
        pool.restore(ghosts)
        return pool

    def restore(self, ghosts: Iterable[tuple[str, Ghost]]) -> int:
        """Put saved (group, ghost) pairs back into their groups (sizes capped by this pool's)."""
        n = 0
        for group, g in ghosts:
            bucket = self._bucket(g.round)
            if group == "frozen":
                bucket.frozen.append(g)
            elif group == "history":
                if len(bucket.history) < bucket.history_size:
                    bucket.history.append(g)
                    bucket.evicted += 1
                else:
                    continue
            else:
                bucket.recent.append(g)
            n += 1
        return n

    def import_frozen(self, path: str | Path, rng: random.Random, groups: Iterable[str] = GROUPS,
                      allow_engine_mismatch: bool = False) -> int:
        """Add every ghost of a saved pool as frozen, tagged IMPORTED_SOURCE. Returns how many.
        Checks the engine stamp like `load`."""
        groups = set(groups)
        header, ghosts = self.read(path)
        check_engine(header, path, allow_engine_mismatch)
        return self.add((Ghost(g.team, g.round, IMPORTED_SOURCE) for grp, g in ghosts if grp in groups), rng, frozen=True)


class GhostOpponent:
    """An `opponent_fn(game) -> Team` for `SapEnv` that fights ghosts from a pool.

    Uses the game's round and seeded rng, so a seeded game stays reproducible. Falls back to a
    random team (`game.make_opponent()`) with probability `random_prob`, or when no ghost matches.
    `last_source` is the source of the last opponent (RANDOM_SOURCE for a random team).

    sampling="pfsp": `win_rates` maps a round bucket label (round_bucket) to {source: the player's
    win rate against it}; the battle's round picks the bucket (see GhostPool.sample).
    """

    def __init__(
        self,
        pool: GhostPool,
        sources: Iterable[int] | None = None,
        history_prob: float = 0.0,
        random_prob: float = 0.0,
        frozen_prob: float = 0.0,
        sampling: str = "uniform",
        win_rates: dict[str, dict[int, float]] | None = None,
        pfsp_power: float = 2.0,
    ):
        if sampling not in SAMPLING_MODES:
            raise ValueError(f"sampling must be one of {SAMPLING_MODES}, not {sampling!r}")
        self.pool = pool
        self.sources = None if sources is None else set(sources)
        self.history_prob = history_prob
        self.random_prob = random_prob
        self.frozen_prob = frozen_prob
        self.sampling = sampling
        self.win_rates = win_rates or {}
        self.pfsp_power = pfsp_power
        self.last_source = RANDOM_SOURCE

    def __setstate__(self, state):  # pickled before frozen_prob / PFSP existed
        self.__dict__.update(state)
        self.__dict__.setdefault("frozen_prob", 0.0)
        self.__dict__.setdefault("sampling", "uniform")
        self.__dict__.setdefault("win_rates", {})
        self.__dict__.setdefault("pfsp_power", 2.0)

    def __call__(self, game) -> Team:
        ghost = None
        if not (self.random_prob and game.rng.random() < self.random_prob):
            pfsp = {}
            if self.sampling == "pfsp":
                pfsp = dict(sampling="pfsp", win_rates=self.win_rates.get(round_bucket(game.round), {}),
                            pfsp_power=self.pfsp_power)
            ghost = self.pool.sample(game.round, game.rng, self.sources, self.history_prob, self.frozen_prob, **pfsp)
        if ghost is None:
            self.last_source = RANDOM_SOURCE
            return game.make_opponent()
        self.last_source = ghost.source
        return ghost.team

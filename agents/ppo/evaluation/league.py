"""A ratings league: checkpoints and scripted bots play each other, then get Elo-scale ratings.

    python -m agents.ppo.league add runs/a runs/b/checkpoints/update_0400.pt bot:stacker
    python -m agents.ppo.league play --games 50
    python -m agents.ppo.league ratings                 # refit and rewrite the CSVs, no games

All files live in --dir (default runs/league):
  league.json         engine stamp, anchors and the registered players (a checkpoint is pinned
                      by the sha256 of its file)
  matches.jsonl       one row per game, append-only, each stamped with the engine
  ratings.csv         Bradley-Terry Elo with bootstrap interval, games, score, TrueSkill
  winrate_matrix.csv  mean score of the row player against the column player

A match is one game of player A against B's ghosts (`evaluate.head_to_head`): B plays `games`
games of its own on seeds 15000 + i, and every team it fought with becomes a ghost; A then plays
`games` games on seeds 10000 + i against them. A pairing is played in both directions, so A vs
B's ghosts and B vs A's ghosts. A game scores 1 if won, 0.5 if cut off at the round limit,
0 if lost.

Scheduling is Swiss-style: each player not yet scheduled meets the anchors plus the
`--neighbours` players nearest its current rating (players without games sit at the anchors'
mean), in the order they were added, with a refit after each. Pairings already played are not
replayed, so `play` with no new players plays nothing.

One league holds one engine: league.json and every row of matches.jsonl must match this engine's
version and fingerprint, with no override. After an ENGINE_VERSION bump, start a new --dir.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sap.version import EngineMismatchError, engine_stamp

from .ratings import DEFAULT_ANCHORS, MatchResult, TrueSkill, bootstrap_ci, fit_bradley_terry, score_table

DEFAULT_DIR = Path("runs/league")
FORMAT_VERSION = 1
PRIOR_SD = 1000.0  # Elo points: weak, only keeps perfect records (e.g. 2-0) finite
H2H_SEED = 0


def game_outcome(won: bool, truncated: bool) -> float:
    """A game's score: 1 won, 0.5 cut off at the round limit, 0 lost."""
    return 1.0 if won else 0.5 if truncated else 0.0


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Player:
    id: str
    spec: str           # bot:<name> or the resolved checkpoint path
    kind: str           # "bot" or "checkpoint"
    sha256: str = ""    # checkpoint file hash at `add`
    added: str = ""
    scheduled: bool = False  # its Swiss round (anchors + neighbours) has been played


@dataclass
class LeagueConfig:
    engine_version: int
    engine_fingerprint: str
    anchors: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ANCHORS))
    players: list[Player] = field(default_factory=list)
    format: int = FORMAT_VERSION


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _check_stamp(stored: dict, source: str) -> None:
    want = engine_stamp()
    have = {k: stored.get(k) for k in want}
    if have != want:
        raise EngineMismatchError(
            f"{source} was made with engine version {have['engine_version']} (fingerprint "
            f"{have['engine_fingerprint']}), this engine is version {want['engine_version']} "
            f"(fingerprint {want['engine_fingerprint']}). A league holds one engine only: start a new "
            "league with --dir.")


class League:
    def __init__(self, root: str | Path = DEFAULT_DIR, anchors: dict[str, float] | None = None):
        self.root = Path(root)
        self.config_path = self.root / "league.json"
        self.matches_path = self.root / "matches.jsonl"
        if self.config_path.exists():
            d = json.loads(self.config_path.read_text(encoding="utf-8"))
            _check_stamp(d, str(self.config_path))
            self.config = LeagueConfig(**{**d, "players": [Player(**p) for p in d["players"]]})
            if anchors is not None and anchors != self.config.anchors:
                raise ValueError(f"{self.config_path} already has anchors {self.config.anchors}; "
                                 "anchors are set when a league is created")
        else:
            anchors = dict(DEFAULT_ANCHORS if anchors is None else anchors)
            if bad := [a for a in anchors if not a.startswith("bot:")]:
                raise ValueError(f"anchors must be scripted bots (bot:<name>), got {bad}")
            self.config = LeagueConfig(**engine_stamp(), anchors=anchors)
            for a in anchors:
                self._register(a)
        self._models = {}
        self._pools = {}

    # --- registry --------------------------------------------------------------------------
    @property
    def players(self) -> list[Player]:
        return self.config.players

    @property
    def anchors(self) -> dict[str, float]:
        return self.config.anchors

    def player(self, pid: str) -> Player:
        for p in self.players:
            if p.id == pid:
                return p
        raise KeyError(f"no player {pid!r} in {self.config_path}")

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.config), indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.config_path)

    def _register(self, spec: str, name: str | None = None) -> Player:
        if spec.startswith("bot:"):
            from agents.baselines import BOTS  # lazy: agents.baselines imports agents.ppo

            if spec[4:] not in BOTS:
                raise ValueError(f"unknown bot {spec[4:]!r} (have {sorted(BOTS)})")
            player = Player(name or spec, spec, "bot", added=_now())
        else:
            import torch

            from sap.version import check_engine

            from ..cli.watch import resolve_checkpoint

            path = resolve_checkpoint(spec).resolve()
            check_engine(torch.load(path, map_location="cpu", weights_only=False), path)
            sha = file_sha256(path)
            run = path.parent.parent.name if path.parent.name == "checkpoints" else path.parent.name
            player = Player(name or f"{run}/{path.stem}@{sha[:8]}", str(path), "checkpoint", sha, _now())
        if any(p.id == player.id for p in self.players):
            raise ValueError(f"{player.id!r} is already in the league")
        self.players.append(player)
        return player

    def add(self, spec: str, name: str | None = None) -> Player:
        """Register a player (`bot:<name>`, a checkpoint file or a run dir) and save league.json."""
        player = self._register(spec, name)
        self.save()
        return player

    def load_model(self, pid: str):
        """The player's network or bot. A checkpoint must still have the hash it was added with."""
        if pid not in self._models:
            p = self.player(pid)
            if p.kind == "bot":
                from agents.baselines import make_bot

                self._models[pid] = make_bot(p.spec[4:])
            else:
                from ..core.checkpoints import load_checkpoint

                if not Path(p.spec).exists():
                    raise FileNotFoundError(f"{pid}: checkpoint {p.spec} is gone")
                if file_sha256(p.spec) != p.sha256:
                    raise ValueError(f"{pid}: {p.spec} changed since it was added (best.pt and latest.pt "
                                     "move as training goes on); add it again under a new name")
                self._models[pid], _, _ = load_checkpoint(p.spec, device="cpu")
        return self._models[pid]

    # --- matches ---------------------------------------------------------------------------
    def rows(self) -> list[dict]:
        if not self.matches_path.exists():
            return []
        out = []
        with open(self.matches_path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    row = json.loads(line)
                    _check_stamp(row, f"{self.matches_path} line {n}")
                    out.append(row)
        return out

    def results(self) -> list[MatchResult]:
        return [MatchResult(r["player"], r["opponent"], r["outcome"]) for r in self.rows()]

    def played_pairs(self) -> set[frozenset]:
        return {frozenset((r["player"], r["opponent"])) for r in self.rows()}

    def _append(self, rows: list[dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.matches_path, "a", encoding="utf-8") as f:  # append-only
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def play_direction(self, player: str, opponent: str, games: int, greedy: bool = False) -> list[dict]:
        """`player`'s games against `opponent`'s ghosts; appends and returns the rows."""
        from .evaluate import h2h_ghosts, head_to_head

        key = (opponent, games, greedy)
        if key not in self._pools:
            self._pools[key] = h2h_ghosts(self.load_model(opponent), games, seed=H2H_SEED, greedy=greedy)
        records = head_to_head(self.load_model(player), None, games, seed=H2H_SEED, greedy=greedy,
                               pool=self._pools[key])
        stamp, time = engine_stamp(), _now()
        rows = [{
            "player": player, "opponent": opponent, "seed": r.seed,
            "outcome": game_outcome(r.won, r.truncated), "won": r.won, "truncated": r.truncated,
            "wins": r.wins, "losses": r.losses, "draws": r.draws, "rounds": r.rounds,
            "battles": [{"round": s.round, "outcome": s.battle["outcome"]} for s in r.steps if s.battle],
            "games": games, "greedy": greedy, **stamp, "time": time,
        } for r in records]
        self._append(rows)
        return rows

    def play_pairing(self, a: str, b: str, games: int, greedy: bool = False) -> list[dict]:
        return self.play_direction(a, b, games, greedy) + self.play_direction(b, a, games, greedy)

    # --- ratings and scheduling ------------------------------------------------------------
    def current_ratings(self, prior_sd: float | None = PRIOR_SD) -> dict[str, float]:
        """Bradley-Terry ratings of every player; players without games at the anchors' mean."""
        mean = sum(self.anchors.values()) / len(self.anchors)
        fit = fit_bradley_terry(self.results(), self.anchors, prior_sd) if self.rows() else {}
        return {p.id: fit.get(p.id, self.anchors.get(p.id, mean)) for p in self.players}

    def opponents_for(self, pid: str, ratings: dict[str, float], neighbours: int) -> list[str]:
        """The anchors plus the `neighbours` other players nearest `pid`'s rating (ties: added first)."""
        order = {p.id: i for i, p in enumerate(self.players)}
        others = [p.id for p in self.players if p.id != pid and p.id not in self.anchors]
        near = sorted(others, key=lambda q: (abs(ratings[q] - ratings[pid]), order[q]))[:neighbours]
        return [a for a in self.anchors if a != pid] + near

    def play(self, games: int = 50, neighbours: int = 6, greedy: bool = False,
             prior_sd: float | None = PRIOR_SD, log=print) -> int:
        """Swiss round for every player not yet scheduled. Returns the number of games played."""
        played, n = self.played_pairs(), 0
        for p in self.players:
            if p.scheduled or p.id in self.anchors:
                continue
            self.load_model(p.id)  # fail early on a changed checkpoint
            ratings = self.current_ratings(prior_sd)
            for q in self.opponents_for(p.id, ratings, neighbours):
                if frozenset((p.id, q)) in played:
                    continue
                rows = self.play_pairing(p.id, q, games, greedy)
                played.add(frozenset((p.id, q)))
                n += len(rows)
                score = sum(r["outcome"] for r in rows if r["player"] == p.id) + \
                    sum(1 - r["outcome"] for r in rows if r["player"] == q)
                log(f"  {p.id} vs {q}: {score:g} / {len(rows)}")
            p.scheduled = True
            self.save()
        return n

    def table(self, prior_sd: float | None = PRIOR_SD, n_boot: int = 200, seed: int = 0) -> list[dict]:
        """One row per player, sorted by Elo (players without games last)."""
        results = self.results()
        fit = fit_bradley_terry(results, self.anchors, prior_sd) if results else {}
        ci = bootstrap_ci(results, self.anchors, prior_sd, n=n_boot, seed=seed) if results and n_boot else {}
        ts = TrueSkill().rate_all(results)
        games, points = {}, {}
        for m in results:
            for who, s in ((m.player, m.outcome), (m.opponent, 1 - m.outcome)):
                games[who] = games.get(who, 0) + 1
                points[who] = points.get(who, 0.0) + s
        rows = []
        for p in self.players:
            mu, sigma = ts.get(p.id) if p.id in ts.players else (math.nan, math.nan)
            lo, hi = ci.get(p.id, (math.nan, math.nan))
            n = games.get(p.id, 0)
            rows.append({
                "player": p.id, "kind": p.kind, "anchor": p.id in self.anchors,
                "elo": fit.get(p.id, math.nan), "ci_low": lo, "ci_high": hi,
                "games": n, "score": points.get(p.id, 0.0) / n if n else math.nan,
                "ts_mu": mu, "ts_sigma": sigma, "ts_conservative": mu - 3 * sigma,
            })
        rows.sort(key=lambda r: (math.isnan(r["elo"]), -r["elo"] if not math.isnan(r["elo"]) else 0))
        return rows

    def write_outputs(self, prior_sd: float | None = PRIOR_SD, n_boot: int = 200) -> list[dict]:
        """Write ratings.csv and winrate_matrix.csv; returns the ratings rows."""
        self.root.mkdir(parents=True, exist_ok=True)
        rows = self.table(prior_sd, n_boot)
        fmt = lambda v: "" if isinstance(v, float) and math.isnan(v) else (f"{v:.4g}" if isinstance(v, float) else v)  # noqa: E731
        with open(self.root / "ratings.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.1f}" if k in ("elo", "ci_low", "ci_high") and not math.isnan(v) else fmt(v))
                            for k, v in r.items()})
        order = [r["player"] for r in rows]
        scores = score_table(self.results())
        with open(self.root / "winrate_matrix.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["player \\ opponent", *order])
            for a in order:
                w.writerow([a, *("" if (a, b) not in scores else f"{scores[a, b][0]:.3f}" for b in order)])
        return rows


# --- CLI ---------------------------------------------------------------------------------------
def _print_table(rows: list[dict]) -> None:
    print(f"{'player':<40} {'elo':>7} {'95% CI':>15} {'games':>6} {'score':>6} {'mu-3sd':>7}")
    for r in rows:
        elo = "" if math.isnan(r["elo"]) else f"{r['elo']:.0f}"
        ci = "" if math.isnan(r["ci_low"]) else f"{r['ci_low']:.0f}..{r['ci_high']:.0f}"
        score = "" if math.isnan(r["score"]) else f"{r['score']:.3f}"
        cons = "" if math.isnan(r["ts_conservative"]) else f"{r['ts_conservative']:.1f}"
        mark = " (anchor)" if r["anchor"] else ""
        print(f"{r['player'] + mark:<40} {elo:>7} {ci:>15} {r['games']:>6} {score:>6} {cons:>7}")


def _parse_anchors(items: list[str] | None) -> dict[str, float] | None:
    if not items:
        return None
    out = {}
    for item in items:
        pid, _, rating = item.rpartition("=")
        if not pid:
            raise SystemExit(f"--anchor takes ID=RATING, got {item!r}")
        out[pid] = float(rating)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help=f"league directory (default {DEFAULT_DIR})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="register players: checkpoint files, run dirs (best.pt) or bot:<name>")
    a.add_argument("players", nargs="+")
    a.add_argument("--name", default=None, help="player id (only with a single player)")
    a.add_argument("--anchor", action="append", metavar="BOT=RATING",
                   help="anchor players, only when creating the league (default bot:greedy=1000)")
    for name, help_ in (("play", "play the Swiss round of every new player, then write the CSVs"),
                        ("ratings", "refit and write ratings.csv and winrate_matrix.csv (no games)")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--prior-sd", type=float, default=PRIOR_SD, help="Gaussian prior sd in Elo points; 0 = pure MLE")
        p.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples for the CI (0 = none)")
        if name == "play":
            p.add_argument("--games", type=int, default=50, help="games per direction of each pairing")
            p.add_argument("--neighbours", type=int, default=6, help="players near its rating each new player meets")
            p.add_argument("--greedy", action="store_true", help="argmax actions for checkpoints")
    args = ap.parse_args(argv)

    if args.cmd == "add":
        if args.name and len(args.players) > 1:
            ap.error("--name needs a single player")
        league = League(args.dir, anchors=_parse_anchors(args.anchor))
        for spec in args.players:
            print(f"added {league.add(spec, args.name).id}")
        league.save()
        return 0

    league = League(args.dir)
    prior_sd = args.prior_sd or None
    if args.cmd == "play":
        n = league.play(args.games, args.neighbours, args.greedy, prior_sd)
        print(f"played {n} games ({league.matches_path})")
    rows = league.write_outputs(prior_sd, args.bootstrap)
    _print_table(rows)
    print(f"wrote {league.root / 'ratings.csv'} and {league.root / 'winrate_matrix.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

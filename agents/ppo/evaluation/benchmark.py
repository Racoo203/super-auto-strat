"""A fixed benchmark: a frozen ghost pool every run is measured against (the training objective).

    python -m agents.ppo.benchmark build --out benchmarks/bench-v1.jsonl            # bots only
    python -m agents.ppo.benchmark build --out benchmarks/bench-v2.jsonl --checkpoint runs/x
    python -m agents.ppo.benchmark info benchmarks/bench-v1.jsonl
    python -m agents.ppo.benchmark eval benchmarks/bench-v1.jsonl bot:greedy        # or a checkpoint

A benchmark file is a GhostPool file (sap/ghosts.py format) whose ghosts are all in the frozen
group. Its header adds `benchmark` (the name), `contents` (who built the ghosts: label, source id,
games, seed, ghost count) and `created`, next to the engine stamp. Contributors are the scripted
bots (agents/baselines) and, optionally, checkpoints; each plays its games via
evaluate.ghosts_from and every team it fought with becomes a ghost.

Rules:
  * Benchmarks are never edited in place: `build` refuses an existing file. A new tier is a new file.
  * `build` appends a row describing the file to README.md next to it (benchmarks/README.md).
  * A benchmark is only valid for the engine it was built under: `load_benchmark` refuses any
    other engine version or fingerprint, with no override (scores from other rules don't compare).

Evaluation (`evaluate_benchmark`): policy 0 plays `n` games against
GhostOpponent(pool, frozen_prob=1.0) on fixed seeds BENCH_SEED + EVAL_SEED_OFFSET + i (the same
for every run, whatever its cfg.run.seed), logged as eval/bench/* (summarize_records keys) plus the
battle win rate per round bucket (eval/bench/battle_win_rate/r1-4, r5-8, r9+).
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from sap.ghosts import GhostOpponent, GhostPool
from sap.version import check_engine

from .evaluate import EpisodeRecord, evaluate, ghosts_from, summarize_records

BENCH_SEED = 0  # eval games use seeds BENCH_SEED + EVAL_SEED_OFFSET + i, independent of the run's seed
BENCH_PREFIX = "eval/bench/"
DEFAULT_BOTS = ("greedy", "stacker", "buy_one")
# (label, first round, last round or None = no upper bound)
ROUND_BUCKETS = (("r1-4", 1, 4), ("r5-8", 5, 8), ("r9+", 9, None))

README_INTRO = """# Benchmarks

Fixed ghost pools that training runs are measured against (`eval.benchmark`, see
[docs/metrics.md](../docs/metrics.md) and [decision 0002](../docs/decisions/0002-objective.md)).
Each file is a GhostPool file whose header records the engine version and its contents.

Rules: a benchmark is **never edited in place**; a new tier gets a new file, built with
`python -m agents.ppo.benchmark build`. A benchmark is valid only for the engine it was built
under: training refuses one from another engine version.

| File | Name | Engine (version, fingerprint) | Contents | Ghosts | Built |
|---|---|---|---|---|---|
"""


def _load_contributor(spec: str):
    """`bot:<name>` -> a scripted bot; anything else -> a checkpoint path or run dir (engine checked)."""
    if spec.startswith("bot:"):
        from agents.baselines import make_bot  # lazy: agents.baselines imports agents.ppo

        return make_bot(spec[4:])
    import torch

    from ..core.checkpoints import load_checkpoint
    from ..cli.watch import resolve_checkpoint

    path = resolve_checkpoint(spec)
    check_engine(torch.load(path, map_location="cpu", weights_only=False), path)
    model, _, _ = load_checkpoint(path, device="cpu")
    return model


def build_benchmark(
    out: str | Path,
    *,
    bots: tuple[str, ...] = DEFAULT_BOTS,
    games: int = 500,
    seed: int = 0,
    checkpoints: tuple[str, ...] = (),
    checkpoint_games: int = 500,
    name: str | None = None,
    readme: bool = True,
    env_kwargs: dict | None = None,
) -> Path:
    """Play each contributor's games and save every team it fought with as one frozen benchmark
    pool at `out`. Refuses to overwrite. Contributor i gets ghost source id i. Returns `out`."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: benchmarks are never edited in place, write a new file")
    specs = [(f"bot:{b}", games) for b in bots] + [(str(c), checkpoint_games) for c in checkpoints]
    if not specs:
        raise ValueError("a benchmark needs at least one bot or checkpoint")
    pool, contents = GhostPool(), []
    for source, (label, n) in enumerate(specs):
        before = len(pool)
        ghosts_from(_load_contributor(label), n, seed=seed, source=source, env_kwargs=env_kwargs,
                    pool=pool, frozen=True)
        contents.append({"label": label, "source": source, "games": n, "seed": seed, "ghosts": len(pool) - before})
    name = name or out.stem
    created = date.today().isoformat()
    pool.save(out, benchmark=name, contents=contents, created=created)
    if readme:
        _add_readme_row(out, name, contents, len(pool), created)
    return out


def _add_readme_row(out: Path, name: str, contents: list[dict], n_ghosts: int, created: str) -> Path:
    from sap.version import engine_stamp

    readme = out.parent / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else README_INTRO
    stamp = engine_stamp()
    what = ", ".join(f"{c['label']} ({c['games']} games, seed {c['seed']})" for c in contents)
    row = (f"| `{out.name}` | {name} | {stamp['engine_version']}, `{stamp['engine_fingerprint']}` | "
           f"{what} | {n_ghosts} | {created} |\n")
    if not text.endswith("\n"):
        text += "\n"
    readme.write_text(text + row, encoding="utf-8")
    return readme


def load_benchmark(path: str | Path) -> tuple[GhostPool, dict]:
    """(pool, header) of a benchmark file. Raises sap.version.EngineMismatchError if it was built
    under a different engine (no override), ValueError if the file is not a benchmark."""
    header, ghosts = GhostPool.read(path)
    if "benchmark" not in header:
        raise ValueError(f"{path} is a ghost pool but not a benchmark (no 'benchmark' in its header); "
                         "build one with python -m agents.ppo.benchmark build")
    check_engine(header, path, allow_mismatch=False)
    pool = GhostPool(header["recent_per_round"], header["history_per_round"])
    pool.restore(ghosts)
    return pool, header


def round_bucket_win_rates(records: list[EpisodeRecord], prefix: str = BENCH_PREFIX) -> dict[str, float]:
    """Battles won / battles fought (draws in the denominator) per round bucket, pooled over the
    games. Keys {prefix}battle_win_rate/r1-4, /r5-8, /r9+; a bucket without battles is left out."""
    out = {}
    for label, lo, hi in ROUND_BUCKETS:
        outcomes = [s.battle["outcome"] for r in records for s in r.steps
                    if s.battle and s.round >= lo and (hi is None or s.round <= hi)]
        if outcomes:
            out[f"{prefix}battle_win_rate/{label}"] = sum(o == "win" for o in outcomes) / len(outcomes)
    return out


def evaluate_benchmark(
    model,
    pool: GhostPool,
    n_episodes: int,
    *,
    greedy: bool = False,
    env_kwargs: dict | None = None,
    prefix: str = BENCH_PREFIX,
) -> tuple[dict[str, float], list[EpisodeRecord]]:
    """`model` (a network or a scripted Policy) against the benchmark ghosts on fixed seeds.
    Returns (metrics, records)."""
    kwargs = {**(env_kwargs or {}), "opponent_fn": GhostOpponent(pool, frozen_prob=1.0)}
    records = evaluate(model, n_episodes, seed=BENCH_SEED, greedy=greedy, env_kwargs=kwargs, record_frames=False)
    return {**summarize_records(records, prefix=prefix), **round_bucket_win_rates(records, prefix)}, records


# --- CLI ---------------------------------------------------------------------------------------
def _info(path: str) -> None:
    header, ghosts = GhostPool.read(path)
    print(f"{path}: benchmark {header.get('benchmark', '(none: not a benchmark)')!r}, built {header.get('created', '?')}")
    print(f"  engine version {header.get('engine_version')}, fingerprint {header.get('engine_fingerprint')}")
    print(f"  {len(ghosts)} ghosts over rounds {sorted({g.round for _, g in ghosts})}")
    for c in header.get("contents", []):
        print(f"  source {c['source']}: {c['label']}  {c['games']} games, seed {c['seed']}, {c['ghosts']} ghosts")


def _eval(path: str, player: str, episodes: int, greedy: bool) -> dict[str, float]:
    pool, header = load_benchmark(path)
    metrics, _ = evaluate_benchmark(_load_contributor(player), pool, episodes, greedy=greedy)
    print(f"{player} vs {header['benchmark']} ({episodes} games, seeds from {BENCH_SEED}):")
    for k, v in metrics.items():
        print(f"  {k:<40} {v:.3f}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a new benchmark file (never overwrites)")
    b.add_argument("--out", required=True, help="e.g. benchmarks/bench-v1.jsonl")
    b.add_argument("--bots", nargs="*", default=list(DEFAULT_BOTS), help=f"scripted bots (default {' '.join(DEFAULT_BOTS)})")
    b.add_argument("--games", type=int, default=500, help="games per bot")
    b.add_argument("--seed", type=int, default=0, help="env seeds seed..seed+games-1 for every contributor")
    b.add_argument("--checkpoint", action="append", default=[], metavar="PATH|RUN", help="also a checkpoint's ghosts (repeatable)")
    b.add_argument("--checkpoint-games", type=int, default=500, help="games per checkpoint")
    b.add_argument("--name", default=None, help="benchmark name (default: the file stem)")
    b.add_argument("--no-readme", action="store_true", help="don't add a row to README.md next to --out")
    i = sub.add_parser("info", help="print a benchmark's header")
    i.add_argument("path")
    e = sub.add_parser("eval", help="score a bot or checkpoint against a benchmark")
    e.add_argument("path")
    e.add_argument("player", help="bot:<name> or a checkpoint path / run dir")
    e.add_argument("--episodes", type=int, default=200)
    e.add_argument("--greedy", action="store_true", help="argmax actions (checkpoints only)")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        out = build_benchmark(args.out, bots=tuple(args.bots), games=args.games, seed=args.seed,
                              checkpoints=tuple(args.checkpoint), checkpoint_games=args.checkpoint_games,
                              name=args.name, readme=not args.no_readme)
        _info(str(out))
    elif args.cmd == "info":
        _info(args.path)
    else:
        _eval(args.path, args.player, args.episodes, args.greedy)
    return 0


if __name__ == "__main__":
    sys.exit(main())

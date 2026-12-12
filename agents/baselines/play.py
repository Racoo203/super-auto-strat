"""Play a scripted bot against random teams and report its win rates; optionally save its teams.

    python -m agents.baselines.play --bot greedy --games 300 --seed 0
    python -m agents.baselines.play --bot stacker --games 500 --save-ghosts ghosts/stacker.jsonl

Game i uses env seed `seed + i`, so a run is reproducible. --save-ghosts writes every team the bot
fought with (one per battle) as a GhostPool file (sap/ghosts.py format, engine-stamped header with
`bot`, `games` and `seed`), all in the frozen group with source BOT_SOURCE, so it can be loaded
with GhostPool.load or GhostPool.import_frozen.
"""

import argparse
import random
import sys
from pathlib import Path

from agents.ppo.evaluation.evaluate import EpisodeRecord, play_episode, summarize_records
from sap.env import SapEnv
from sap.ghosts import Ghost, GhostPool

from .base import BOT_SOURCE
from .registry import BOTS, make_bot


def play(bot_name: str, games: int, seed: int = 0, env_kwargs: dict | None = None,
         ghosts_path: str | Path | None = None) -> tuple[list[EpisodeRecord], GhostPool | None]:
    """Play `games` games of `bot_name` vs random teams on seeds seed..seed+games-1. With
    `ghosts_path`, also save every team the bot fought with and return the pool."""
    bot = make_bot(bot_name)
    env = SapEnv(**(env_kwargs or {}))
    records = [play_episode(bot, env, seed=seed + i, record_frames=False) for i in range(games)]
    snapshots = env.pop_snapshots()
    pool = None
    if ghosts_path is not None:
        pool = GhostPool()
        pool.add([Ghost(team, rnd, BOT_SOURCE) for rnd, team in snapshots], random.Random(seed), frozen=True)
        pool.save(ghosts_path, bot=bot_name, games=games, seed=seed)
    return records, pool


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bot", choices=sorted(BOTS), default="greedy")
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-ghosts", metavar="PATH", help="write the bot's teams as a GhostPool .jsonl")
    args = ap.parse_args(argv)

    records, pool = play(args.bot, args.games, args.seed, ghosts_path=args.save_ghosts)
    s = summarize_records(records)
    print(f"{args.bot}: {args.games} games vs random teams (seeds {args.seed}..{args.seed + args.games - 1})")
    print(f"  game win rate    {s['eval/win_rate']:.3f}")
    print(f"  battle win rate  {s['eval/battle_win_rate']:.3f}")
    print(f"  mean rounds      {s['eval/rounds']:.2f}   wins {s['eval/wins']:.2f}   losses {s['eval/losses']:.2f}")
    print(f"  invalid rate     {s['eval/invalid_rate']:.3f}")
    if pool is not None:
        print(f"  saved {len(pool)} teams to {args.save_ghosts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

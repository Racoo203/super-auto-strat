"""Play a scripted bot against random teams and report its win rates; optionally save its teams.

    python -m agents.baselines.play --bot greedy --games 300 --seed 0
    python -m agents.baselines.play --bot stacker --games 500 --save-ghosts ghosts/stacker.jsonl
    python -m agents.baselines.play --bot search --beam 16 --ghosts benchmarks/bench-v1.jsonl --games 20

Game i uses env seed `seed + i`, so a run is reproducible. --save-ghosts writes every team the bot
fought with (one per battle) as a GhostPool file (sap/ghosts.py format, engine-stamped header with
`bot`, `games` and `seed`), all in the frozen group with source BOT_SOURCE, so it can be loaded
with GhostPool.load or GhostPool.import_frozen.

--beam, --depth, --k-ghosts, --ghosts and --budget-ms are for `search` only. Its --ghosts are the teams
it scores its plans against, not its opponents. With --budget-ms a run is not reproducible.
"""

import argparse
import random
import sys
import time
from pathlib import Path

from agents.ppo.evaluation.evaluate import EpisodeRecord, play_episode, summarize_records
from sap.env import SapEnv
from sap.ghosts import Ghost, GhostPool

from .base import BOT_SOURCE, Bot
from .registry import BOTS, make_bot


SEARCH_OPTIONS = ("beam", "depth", "k_ghosts", "ghosts", "budget_ms")


class TimedBot:
    """A bot that also measures how long its decisions take (not the env's steps or battles)."""

    def __init__(self, bot: Bot):
        self.bot = bot
        self.actions = 0
        self.turns: list[float] = []  # seconds of thinking per turn
        self._round: int | None = None

    def reset(self) -> None:
        self.bot.reset()
        self._round = None

    def act(self, env, obs, mask) -> int:
        if env.game.round != self._round:
            self._round = env.game.round
            self.turns.append(0.0)
        start = time.perf_counter()
        action = self.bot.act(env, obs, mask)
        self.turns[-1] += time.perf_counter() - start
        self.actions += 1
        return action


def play(bot_name: str, games: int, seed: int = 0, env_kwargs: dict | None = None,
         ghosts_path: str | Path | None = None, bot: Bot | TimedBot | None = None) -> tuple[list[EpisodeRecord], GhostPool | None]:
    """Play `games` games of `bot_name` vs random teams on seeds seed..seed+games-1. With
    `ghosts_path`, also save every team the bot fought with and return the pool. `bot` plays in place of
    a default `bot_name` (e.g. one with other options)."""
    bot = bot or make_bot(bot_name)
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
    s = ap.add_argument_group("search bot")
    s.add_argument("--beam", type=int, help="plans kept per search depth (default 16)")
    s.add_argument("--depth", type=int, help="most buy/sell/combine/food actions in a plan (default 12)")
    s.add_argument("--k-ghosts", type=int, help="ghosts each finalist team fights (default 32)")
    s.add_argument("--ghosts", metavar="PATH", help="ghost pool to score teams against (default benchmarks/bench-v1.jsonl)")
    s.add_argument("--budget-ms", type=float, help="thinking time per turn (default 0: no limit)")
    args = ap.parse_args(argv)
    options = {k: v for k in SEARCH_OPTIONS if (v := getattr(args, k)) is not None}
    if options and args.bot != "search":
        ap.error("--" + ", --".join(k.replace("_", "-") for k in options) + " only work with --bot search")

    bot = TimedBot(make_bot(args.bot, **options))
    records, pool = play(args.bot, args.games, args.seed, ghosts_path=args.save_ghosts, bot=bot)
    s = summarize_records(records)
    print(f"{args.bot}: {args.games} games vs random teams (seeds {args.seed}..{args.seed + args.games - 1})")
    print(f"  game win rate    {s['eval/win_rate']:.3f}")
    print(f"  battle win rate  {s['eval/battle_win_rate']:.3f}")
    print(f"  mean rounds      {s['eval/rounds']:.2f}   wins {s['eval/wins']:.2f}   losses {s['eval/losses']:.2f}")
    print(f"  invalid rate     {s['eval/invalid_rate']:.3f}")
    thinking = sum(bot.turns)
    print(f"  speed            {bot.actions / max(thinking, 1e-9):.1f} actions/sec   "
          f"{1000 * thinking / len(bot.turns):.1f} ms per turn (max {1000 * max(bot.turns):.0f})")
    if pool is not None:
        print(f"  saved {len(pool)} teams to {args.save_ghosts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

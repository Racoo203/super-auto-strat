"""Bots by name: what `--bot <name>`, `bot:<name>` in the league and benchmark specs look up, and the command-line options of the search bot."""

import argparse

from .base import Bot
from .bots import BuyOneBot, GreedyBot, StackerBot
from .search import SearchBot

BOTS: dict[str, type[Bot]] = {
    "greedy": GreedyBot, "stacker": StackerBot, "buy_one": BuyOneBot, "search": SearchBot,
}


def make_bot(name: str, **options) -> Bot:
    """A new bot by name (see BOTS). `options` go to its constructor; none = its defaults."""
    if name not in BOTS:
        raise ValueError(f"unknown bot {name!r}; choose from {sorted(BOTS)}")
    return BOTS[name](**options)


SEARCH_OPTIONS = ("beam", "depth", "k_ghosts", "ghosts", "budget_ms")


def add_search_options(ap: argparse.ArgumentParser, beam: int = 16, k_ghosts: int = 32) -> None:
    """The flags of SearchBot's settings. `beam`, `k_ghosts`: the defaults named in the help text."""
    s = ap.add_argument_group("search bot")
    s.add_argument("--beam", type=int, help=f"plans kept per search depth (default {beam})")
    s.add_argument("--depth", type=int, help="most buy/sell/combine/food actions in a plan (default 12)")
    s.add_argument("--k-ghosts", type=int, help=f"ghosts each finalist team fights (default {k_ghosts})")
    s.add_argument("--ghosts", metavar="PATH", help="ghost pool to score teams against (default benchmarks/bench-v1.jsonl)")
    s.add_argument("--budget-ms", type=float, help="thinking time per turn (default 0: no limit)")


def search_options(ap: argparse.ArgumentParser, args: argparse.Namespace, bot: str | None, flag: str) -> dict:
    """The search options given on the command line, for make_bot. An error unless `bot` is "search";
    `flag` is how this command picks it ("--bot search")."""
    options = {k: v for k in SEARCH_OPTIONS if (v := getattr(args, k)) is not None}
    if options and bot != "search":
        ap.error("--" + ", --".join(k.replace("_", "-") for k in options) + f" only work with {flag}")
    return options

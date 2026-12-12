"""Bots by name: what `--bot <name>`, `bot:<name>` in the league and benchmark specs look up."""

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

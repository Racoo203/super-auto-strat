"""Self-play: teams that fought -> ghost pool -> every seat's opponents (pool.py).

The names are re-exported here, so `from agents.ppo.selfplay import harvest` keeps working.
"""

from .pool import (
    ghost_file, harvest, import_ghosts, make_pool, opponent_sources, push_opponents,
    random_opponent_fraction,
)

__all__ = [
    "ghost_file", "harvest", "import_ghosts", "make_pool", "opponent_sources", "push_opponents",
    "random_opponent_fraction",
]

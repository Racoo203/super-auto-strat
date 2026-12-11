"""Self-play: teams that fought -> ghost pool -> every seat's opponents (pool.py), and
prioritised fictitious self-play's win-rate table (pfsp.py).

The names are re-exported here, so `from agents.ppo.selfplay import harvest` keeps working.
"""

from .pfsp import WinRateTable, pfsp_entropy
from .pool import (
    ghost_file, harvest, import_ghosts, make_pool, opponent_sources, push_opponents,
    random_opponent_fraction,
)

__all__ = [
    "WinRateTable", "ghost_file", "harvest", "import_ghosts", "make_pool", "opponent_sources",
    "pfsp_entropy", "push_opponents", "random_opponent_fraction",
]

"""Looking at what was collected: replays and ghost pools as DataFrames (tables), HTML reports
(report), logged rollouts and battle tables (datasets), distilling a teacher into a new network
(distill) and training a network on its own search (expert). The CLIs keep their short names
(python -m agents.ppo.report, .datasets, .distill, .expert).

`from agents.ppo.analysis import load_run` still works: the names of tables.py are re-exported,
lazily, so importing agents.ppo.analysis.datasets (as training does) does not load pandas.
"""

import importlib

_TABLES = {
    "KINDS", "RANDOM_KIND", "RunData", "action_mix", "action_shares", "composition", "ghost_files",
    "ghost_teams", "load_battles", "load_games", "load_ghosts", "load_run", "load_team_pets",
    "parse_team_text", "replay_files", "strength",
}

__all__ = sorted(_TABLES)


def __getattr__(name: str):
    if name in _TABLES:
        return getattr(importlib.import_module(".tables", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

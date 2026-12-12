"""The documented commands keep their short names after the package layout change: each
agents/ppo/<name>.py is a thin entry point for the real module in a subpackage."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]

ENTRY_POINTS = {
    "run": "cli.run", "tune": "cli.tune", "watch": "cli.watch", "replay": "cli.replay", "sweep": "cli.sweep",
    "validate": "evaluation.validate", "benchmark": "evaluation.benchmark", "league": "evaluation.league",
    "report": "analysis.report", "datasets": "analysis.datasets", "distill": "analysis.distill",
    "expert": "analysis.expert",
}


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_import_gives_the_real_module(name):
    # so `import agents.ppo.run as m; monkeypatch.setattr(m, ...)` patches the code that runs
    assert importlib.import_module(f"agents.ppo.{name}") is importlib.import_module(f"agents.ppo.{ENTRY_POINTS[name]}")


@pytest.mark.parametrize("name", sorted(ENTRY_POINTS))
def test_command_help(name):
    out = subprocess.run([sys.executable, "-m", f"agents.ppo.{name}", "--help"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage:")
    assert "RuntimeWarning" not in out.stderr  # runpy: module imported twice


def test_package_exports():
    import agents.ppo as ppo

    assert all(hasattr(ppo, n) for n in ppo.__all__)
    from agents.ppo.analysis import load_run
    from agents.ppo.selfplay import harvest

    assert load_run.__module__ == "agents.ppo.analysis.tables"
    assert harvest.__module__ == "agents.ppo.selfplay.pool"

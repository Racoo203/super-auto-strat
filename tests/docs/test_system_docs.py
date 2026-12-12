"""The system explorer (docs/system/index.html) matches the code, and every path it links to exists."""

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("gymnasium")

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ROOT / "docs" / "system"


def _generator():
    spec = importlib.util.spec_from_file_location("build_system_docs", ROOT / "scripts" / "build_system_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gen():
    return _generator()


@pytest.fixture(scope="module")
def data(gen):
    return gen.build_data()


def test_committed_files_are_up_to_date(gen, data):
    assert gen.check(gen.data_text(data)) == [], "run `make system-docs` and commit docs/system/"


def test_conflicted_files_are_listed_once(gen, monkeypatch):
    """Mid-merge, `git ls-files` prints an unmerged path once per stage."""
    out = SimpleNamespace(stdout="sap/b.py\nsap/b.py\nsap/b.py\nsap/a.py\n")
    monkeypatch.setattr(gen.subprocess, "run", lambda *a, **k: out)
    assert gen._tracked("sap") == ["sap/a.py", "sap/b.py"]


def test_data_matches_the_engine(data):
    from sap.env.actions import ACTIONS
    from sap.env.observation import OBS_SIZE

    assert data["actions"]["count"] == len(ACTIONS) == sum(k["count"] for k in data["actions"]["kinds"])
    assert data["observation"]["size"] == OBS_SIZE == data["observation"]["blocks"][-1]["end"]
    assert all(b["size"] == b["slots"] * b["unit_size"] for b in data["observation"]["blocks"])


def test_every_config_key_is_listed(data):
    from agents.ppo.config import FLAT_KEYS

    listed = {f["key"] for g in data["config"] for f in g["fields"]}
    assert listed == set(FLAT_KEYS.values())


def test_metric_keys_are_parsed(data):
    keys = {k for s in data["metrics"] for m in s["metrics"] for k in m["keys"]}
    assert {"train/win_rate", "loss/policy", "perf/sps", "eval/bench/win_rate"} <= keys
    assert all("/" in k for k in keys)


def test_comments_and_sections_are_read(data):
    fields = {f["key"]: f for g in data["config"] for f in g["fields"]}
    assert fields["env.max_shop_actions"]["comment"].startswith("the round ends automatically")
    assert fields["ppo.gamma"]["section"] == "returns / advantages"
    assert fields["run.seed"]["section"] == ""  # sections don't leak across classes


def _page_paths() -> list[str]:
    """Repo paths the page links to: data-src="..." attributes and relative href="..." links, both in
    the template, plus the source paths named in data.json."""
    template = (SYSTEM / "template.html").read_text(encoding="utf-8")
    paths = re.findall(r'data-src="([^"]+)"', template)
    for href in re.findall(r'href="([^"#:$]+)"', template):  # skip ${...}: built by the script
        paths.append((SYSTEM / href).resolve().relative_to(ROOT).as_posix())
    paths.append("docs/system/vendor/mermaid.tiny.js")
    data = json.loads((SYSTEM / "data.json").read_text(encoding="utf-8"))
    paths += [data["engine"]["source"], data["observation"]["source"], *data["actions"]["sources"].values()]
    paths += [m["path"] for m in data["packages"]] + [d["file"] for d in data["decisions"]]
    paths += [d["file"] for d in data["docs"]]
    return sorted(set(paths))


@pytest.mark.parametrize("path", _page_paths())
def test_linked_path_exists(path):
    assert (ROOT / path).exists(), f"docs/system links to {path}, which does not exist"

"""Build the system explorer page (docs/system/index.html) from the code.

    uv run python scripts/build_system_docs.py           # write docs/system/data.json and index.html
    uv run python scripts/build_system_docs.py --check   # exit 1 if either is out of date (CI)

Every fact on the page comes from here: the action table, the observation layout, the config keys,
the game constants, the engine version, the metric keys (docs/metrics.md), the package tree and the
decision records. data.json holds them and is deterministic (no dates, no commit), so CI can check
that it matches the code. index.html is docs/system/template.html with data.json inlined and the
current commit filled in for the GitHub links; --check compares it with the template rendered at
the commit it already names.
"""

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tokenize
from dataclasses import MISSING, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "docs" / "system"
DATA_FILE = OUT_DIR / "data.json"
PAGE_FILE = OUT_DIR / "index.html"
TEMPLATE_FILE = OUT_DIR / "template.html"
REPO_URL = "https://github.com/Racoo203/super-auto-strat"

DATA_MARK = "/*__SYSTEM_DATA__*/"
COMMIT_MARK = "__COMMIT__"
DATA_RE = re.compile(r'(<script id="system-data" type="application/json">)(.*?)(</script>)', re.S)
COMMIT_RE = re.compile(r'<meta name="commit" content="([0-9a-f]*)">')
SECTION_RE = re.compile(r"#\s*---\s*(.*?)\s*---")


# --- source comments ---------------------------------------------------------------------------
def _comments(path: Path) -> tuple[dict[int, str], set[int]]:
    """Comment text by line, and the lines that hold nothing but a comment."""
    text = path.read_text(encoding="utf-8")
    comments, code_lines = {}, set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            comments[tok.start[0]] = tok.string
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                              tokenize.ENDMARKER):
            for line in range(tok.start[0], tok.end[0] + 1):
                code_lines.add(line)
    return comments, {line for line in comments if line not in code_lines}


def _clean(comment: str) -> str:
    return comment.lstrip("#").strip()


def _describe(node: ast.stmt, comments: dict[int, str], only: set[int], floor: int = 0) -> tuple[str, str]:
    """(comment, section) for an assignment: its inline comment, else the comment lines right
    above it; section = the nearest '# --- name ---' divider above it and below `floor` (or '')."""
    inline = comments.get(node.end_lineno) if node.end_lineno not in only else None
    above, line = [], node.lineno - 1
    while line in only and not SECTION_RE.match(comments[line].strip()):
        above.insert(0, _clean(comments[line]))
        line -= 1
    parts = [*above, _clean(inline)] if inline else above
    section, line = "", node.lineno - 1
    while line > floor:
        m = SECTION_RE.match(comments.get(line, "").strip()) if line in only else None
        if m:
            section = m.group(1)
            break
        line -= 1
    return " ".join(p for p in parts if p), section


def _jsonable(value):
    if isinstance(value, tuple | list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# --- sections of data.json ---------------------------------------------------------------------
def engine_data() -> dict:
    from sap import config
    from sap.version import ENGINE_VERSION, engine_fingerprint

    return {"version": ENGINE_VERSION, "fingerprint": engine_fingerprint(), "pack": config.PACK,
            "source": "sap/version.py"}


def game_constants() -> list[dict]:
    from sap import config

    path = ROOT / "sap" / "config.py"
    comments, only = _comments(path)
    out = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.isupper():
                comment, _ = _describe(node, comments, only)
                out.append({"name": name, "value": _jsonable(getattr(config, name)), "comment": comment,
                            "line": node.lineno})
    return out


def actions_data() -> dict:
    from sap.env.actions import ACTIONS, describe_action
    from sap.env.masking import LEGALITY_RULES

    kinds: dict[str, dict] = {}
    for index, (kind, a, b) in enumerate(ACTIONS):
        entry = kinds.setdefault(kind, {"kind": kind, "rule": LEGALITY_RULES[kind], "actions": []})
        entry["actions"].append({"index": index, "a": a, "b": b, "label": describe_action(index)})
    for entry in kinds.values():
        entry["count"] = len(entry["actions"])
    return {"count": len(ACTIONS), "kinds": list(kinds.values()),
            "sources": {"actions": "sap/env/actions.py", "masking": "sap/env/masking.py"}}


def observation_data() -> dict:
    from sap import config
    from sap.env import observation as obs

    slots = {"globals": 1, "team": config.TEAM_SIZE, "shop_pets": config.MAX_STORE_PET_SLOTS,
             "shop_items": config.MAX_STORE_ITEM_SLOTS}
    unit = {"globals": "globals", "team": "pet", "shop_pets": "pet", "shop_items": "item"}
    blocks = []
    for name, (start, end) in obs.observation_layout().items():
        blocks.append({"name": name, "start": start, "end": end, "size": end - start, "slots": slots[name],
                       "unit": unit[name], "unit_size": (end - start) // slots[name]})
    field_table = {block: [{"name": n, "width": w, "scaling": s} for n, w, s in rows]
                   for block, rows in obs.OBS_FIELDS.items()}
    return {"size": obs.OBS_SIZE, "high": obs.OBS_HIGH, "blocks": blocks, "fields": field_table,
            "species": obs.SPECIES, "perks": obs.PERK_NAMES, "items": obs.ITEM_NAMES,
            "source": "sap/env/observation.py"}


def config_data() -> list[dict]:
    from agents.ppo import config as cfg

    path = ROOT / "agents" / "ppo" / "config.py"
    comments, only = _comments(path)
    classes = {n.name: n for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef)}
    groups = []
    for group, klass in cfg.GROUPS.items():
        node = classes[klass.__name__]
        assigns = {n.target.id: n for n in node.body if isinstance(n, ast.AnnAssign)}
        rows = []
        for f in fields(klass):
            default = f.default if f.default is not MISSING else f.default_factory()
            comment, section = _describe(assigns[f.name], comments, only, floor=node.lineno)
            rows.append({"key": f"{group}.{f.name}", "type": ast.unparse(assigns[f.name].annotation),
                         "default": _jsonable(default), "comment": comment, "section": section,
                         "line": assigns[f.name].lineno})
        groups.append({"group": group, "class": klass.__name__, "doc": ast.get_docstring(node) or "",
                       "line": node.lineno, "fields": rows})
    return groups


def metrics_data() -> list[dict]:
    """Metric keys from the tables in docs/metrics.md: rows whose first cell is a backticked key
    with a '/' in it, grouped by the '##' section they sit under."""
    sections: list[dict] = []
    heading = ""
    for line in (ROOT / "docs" / "metrics.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            continue
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        keys = re.findall(r"`([^`]+)`", cells[0])
        if not keys or "/" not in keys[0]:
            continue
        base = keys[0].rsplit("/", 1)[0]
        keys = [keys[0], *(base + k if k.startswith("/") else k for k in keys[1:])]
        if not sections or sections[-1]["section"] != heading:
            sections.append({"section": heading, "metrics": []})
        sections[-1]["metrics"].append({"keys": keys, "definition": cells[1] if len(cells) > 1 else ""})
    return sections


def _tracked(*paths: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--", *paths], cwd=ROOT, capture_output=True, text=True, check=True)
    # During a merge, git lists a conflicted file once per stage; the set keeps one.
    return sorted(set(out.stdout.split()))


def packages_data() -> list[dict]:
    """Every tracked module under sap/ and agents/ with its docstring's first line."""
    modules = []
    for rel in _tracked("sap", "agents"):
        if not rel.endswith(".py"):
            continue
        doc = ast.get_docstring(ast.parse((ROOT / rel).read_text(encoding="utf-8"))) or ""
        modules.append({"path": rel, "doc": doc.strip().splitlines()[0] if doc.strip() else ""})
    return modules


def _first_sentence(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(text.split())).removeprefix("- ")
    text = text.replace("**", "")
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return m.group(1) if m else text


def decisions_data() -> list[dict]:
    out = []
    for path in sorted((ROOT / "docs" / "decisions").glob("[0-9]*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        status = next((ln[len("Status:"):].strip() for ln in lines if ln.startswith("Status:")), "")
        decision, inside = [], False
        for ln in lines:
            if ln.startswith("## "):
                if inside:
                    break
                inside = ln.strip() == "## Decision"
                continue
            if inside:
                if not ln.strip() and decision:
                    break
                if ln.strip():
                    decision.append(ln.strip())
        out.append({"file": _rel(path), "title": title, "status": _first_sentence(status),
                    "summary": _first_sentence(" ".join(decision))})
    return out


def docs_data() -> list[dict]:
    out = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        first = next((ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("# ")), "")
        out.append({"file": _rel(path), "title": first.lstrip("# ").strip()})
    return out


def build_data() -> dict:
    return {
        "repo": REPO_URL,
        "engine": engine_data(),
        "game": game_constants(),
        "actions": actions_data(),
        "observation": observation_data(),
        "config": config_data(),
        "metrics": metrics_data(),
        "packages": packages_data(),
        "decisions": decisions_data(),
        "docs": docs_data(),
    }


# --- output ------------------------------------------------------------------------------------
def data_text(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def render(template: str, data: str, commit: str) -> str:
    return template.replace(DATA_MARK, data.replace("</", "<\\/").rstrip("\n")).replace(COMMIT_MARK, commit)


def head_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def check(data: str) -> list[str]:
    """What is out of date: data.json vs the code, index.html vs template + data.json."""
    problems = []
    if not DATA_FILE.exists() or DATA_FILE.read_text(encoding="utf-8") != data:
        problems.append(f"{_rel(DATA_FILE)} differs from the code")
    if not TEMPLATE_FILE.exists():
        return problems
    page = PAGE_FILE.read_text(encoding="utf-8") if PAGE_FILE.exists() else ""
    m = COMMIT_RE.search(page)
    if not m or page != render(TEMPLATE_FILE.read_text(encoding="utf-8"), data, m.group(1)):
        problems.append(f"{_rel(PAGE_FILE)} differs from {_rel(TEMPLATE_FILE)} + {_rel(DATA_FILE)}")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if data.json or index.html is out of date")
    args = parser.parse_args(argv)
    data = data_text(build_data())
    if args.check:
        problems = check(data)
        for p in problems:
            print(f"out of date: {p}. Run `make system-docs` and commit the result.", file=sys.stderr)
        return 1 if problems else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write(DATA_FILE, data)
    if TEMPLATE_FILE.exists():
        _write(PAGE_FILE, render(TEMPLATE_FILE.read_text(encoding="utf-8"), data, head_commit()))
    print(f"wrote {_rel(DATA_FILE)}" + (f" and {_rel(PAGE_FILE)}" if TEMPLATE_FILE.exists() else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

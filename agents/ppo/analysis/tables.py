"""What the agents built and how it played out, as pandas DataFrames.

    from agents.ppo.analysis import load_run, load_ghosts
    data = load_run("runs/baseline")       # one pass over every replay file of the run
    data.games      one row per recorded game   (kind, update, won, wins, rounds, ret, ...)
    data.battles    one row per battle          (kind, update, round, outcome, team, opponent, ...)
    data.pets       one row per pet that fought (kind, update, round, outcome, slot, name, attack, ...)
    data.actions    action counts per (kind, update, action kind)
    ghosts = load_ghosts("runs/baseline")  # one row per pet in the saved ghost pool

Replay kinds (runs/<run>/replays/...):
    random         update_XXXX.jsonl              policy 0 vs random teams (the sanity floor)
    bench          bench/update_XXXX.jsonl        policy 0 vs the benchmark (eval.benchmark)
    vs_ghosts      vs_ghosts/update_XXXX.jsonl    policy 0 vs the live self-play pool
    vs_imported    vs_imported/update_XXXX.jsonl  policy 0 vs frozen ghosts from selfplay.ghosts_from
    h2h_p0_vs_p1   h2h_p0_vs_p1/update_XXXX.jsonl policy 0 vs policy 1's ghosts

Replays written before battle records carried structured teams (sap/serialize.py) are still read:
the teams are parsed back out of the text frames (`parse_team_text`), with name, stats, level and
perk only.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sap.ghosts import GhostPool
from sap.pets import PET_POOL
from sap.serialize import team_to_dict

from ..cli.replay import action_kind

RANDOM_KIND = "random"
KINDS = (RANDOM_KIND, "bench", "vs_ghosts", "vs_imported", "h2h_p0_vs_p1")
_UPDATE = re.compile(r"update_(\d+)")
# "  [2] Sea Turtle 3/5 Lv2 (1/3) [Melon]"  (progress and perk optional)
_PET_LINE = re.compile(r"^\s*\[(\d+)\]\s+(.+?)\s+(\d+)/(\d+)\s+Lv(\d+)(?:\s+\(\d+/\d+\))?(?:\s+\[(.+?)\])?\s*$")


# --- files -------------------------------------------------------------------------
def replay_files(run_dir: str | Path, kinds=KINDS) -> list[tuple[str, int, Path]]:
    """(kind, update, path) of every replay file of a run, by kind then update."""
    root = Path(run_dir) / "replays"
    out = []
    for kind in kinds:
        folder = root if kind == RANDOM_KIND else root / kind
        for path in sorted(folder.glob("update_*.jsonl")):
            out.append((kind, _update_of(path), path))
    return out


def ghost_files(run_dir: str | Path) -> list[tuple[int, Path]]:
    """(update, path) of every saved ghost-pool snapshot (ghosts/update_XXXX.jsonl)."""
    return [(_update_of(p), p) for p in sorted((Path(run_dir) / "ghosts").glob("update_*.jsonl"))]


def _update_of(path: Path) -> int:
    m = _UPDATE.search(path.stem)
    return int(m.group(1)) if m else -1


# --- teams ----------------------------------------------------------------------------
def parse_team_text(text: str) -> list[dict]:
    """Pets of a rendered team block ("[+] Agent [+]\\n  [1] Ant 2/2 Lv1 (0/2)\\n...") as dicts
    with name, attack, health, level, perk and tier. Empty slots are skipped."""
    pets = []
    for line in text.splitlines():
        m = _PET_LINE.match(line)
        if not m:
            continue
        _, name, atk, hp, lvl, perk = m.groups()
        spec = PET_POOL.get(name)
        pets.append({"name": name, "attack": int(atk), "health": int(hp), "level": int(lvl),
                     "perk": perk, "tier": spec.tier if spec else 0})
    return pets


def _agent_block(frame: str) -> str:
    if "[+] Agent [+]" not in frame:
        return ""
    return frame.split("[+] Agent [+]", 1)[1].split("\n\n", 1)[0]


def composition(pets: list[dict]) -> str:
    """Order-free team key: sorted pet names joined by '+' ("Ant+Fish+Otter")."""
    return "+".join(sorted(p["name"] for p in pets)) or "(empty)"


def strength(pets: list[dict]) -> int:
    """Total attack + health of a team."""
    return sum(p["attack"] + p["health"] for p in pets)


# --- replays --------------------------------------------------------------------------------
@dataclass
class RunData:
    run: str
    games: pd.DataFrame
    battles: pd.DataFrame
    pets: pd.DataFrame
    actions: pd.DataFrame


def load_run(run_dir: str | Path, kinds=KINDS, updates: str | list[int] = "all") -> RunData:
    """Read every replay file of a run once. updates: "all", "latest" (newest file per kind) or a
    list of update numbers."""
    run_dir = Path(run_dir)
    run = run_dir.name
    files = replay_files(run_dir, kinds)
    if updates == "latest":
        newest = {}
        for kind, upd, path in files:
            newest[kind] = (kind, upd, path)
        files = list(newest.values())
    elif updates != "all":
        files = [f for f in files if f[1] in set(updates)]

    games, battles, pets, actions = [], [], [], []
    for kind, update, path in files:
        with open(path, encoding="utf-8") as f:
            for game, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                steps = rec.get("steps", [])
                base = {"run": run, "kind": kind, "update": update, "game": game, "seed": rec.get("seed")}
                games.append({
                    **base, "won": rec["won"], "wins": rec["wins"], "losses": rec["losses"], "draws": rec["draws"],
                    "lives": rec["lives"], "rounds": rec["rounds"], "ret": rec["ret"], "truncated": rec["truncated"],
                    "n_actions": len(steps), "invalid": sum(bool(s.get("invalid")) for s in steps),
                })
                kinds_here = Counter(action_kind(s["label"]) for s in steps)
                kinds_here["invalid"] = sum(bool(s.get("invalid")) for s in steps)
                actions.extend({**base, "action": a, "count": n} for a, n in kinds_here.items() if n)
                for s in steps:
                    b = s.get("battle")
                    if not b:
                        continue
                    team, opp = _battle_teams(b, s)
                    row = {
                        **base, "round": b.get("round", s["round"]), "outcome": b["outcome"],
                        "opponent_source": b.get("opponent_source", -1),
                        "team": team, "opponent": opp,
                        "composition": composition(team), "opp_composition": composition(opp),
                        "team_size": len(team), "opp_size": len(opp),
                        "strength": strength(team), "opp_strength": strength(opp),
                        "mean_level": sum(p["level"] for p in team) / len(team) if team else 0.0,
                    }
                    battles.append(row)
                    for slot, p in enumerate(team):
                        pets.append({**base, "round": row["round"], "outcome": b["outcome"], "slot": slot,
                                     **{k: p.get(k) for k in ("name", "attack", "health", "level", "perk", "tier")}})
    return RunData(
        run,
        pd.DataFrame(games, columns=_GAME_COLS),
        pd.DataFrame(battles, columns=_BATTLE_COLS),
        pd.DataFrame(pets, columns=_PET_COLS),
        pd.DataFrame(actions, columns=["run", "kind", "update", "game", "seed", "action", "count"]),
    )


_BASE = ["run", "kind", "update", "game", "seed"]
_GAME_COLS = _BASE + ["won", "wins", "losses", "draws", "lives", "rounds", "ret", "truncated", "n_actions", "invalid"]
_BATTLE_COLS = _BASE + ["round", "outcome", "opponent_source", "team", "opponent", "composition",
                        "opp_composition", "team_size", "opp_size", "strength", "opp_strength", "mean_level"]
_PET_COLS = _BASE + ["round", "outcome", "slot", "name", "attack", "health", "level", "perk", "tier"]


def _battle_teams(battle: dict, step: dict) -> tuple[list[dict], list[dict]]:
    """(team, opponent) pet dicts of a battle record; parsed from text for old replays."""
    team = battle["team"]["pets"] if battle.get("team") else parse_team_text(_agent_block(step.get("frame", "")))
    if battle.get("opponent_team"):
        opp = battle["opponent_team"]["pets"]
    else:
        opp = parse_team_text(battle.get("opponent", ""))
    return team, opp


def load_games(run_dir, **kw) -> pd.DataFrame:
    return load_run(run_dir, **kw).games


def load_battles(run_dir, **kw) -> pd.DataFrame:
    return load_run(run_dir, **kw).battles


def load_team_pets(run_dir, **kw) -> pd.DataFrame:
    return load_run(run_dir, **kw).pets


def action_mix(run_dir, **kw) -> pd.DataFrame:
    """Share of each action kind per (kind, update): rows = (kind, update), columns = action kinds."""
    a = load_run(run_dir, **kw).actions
    return action_shares(a)


def action_shares(actions: pd.DataFrame) -> pd.DataFrame:
    if actions.empty:
        return pd.DataFrame()
    t = actions.groupby(["kind", "update", "action"])["count"].sum().unstack(fill_value=0)
    acted = t.drop(columns=["invalid"], errors="ignore").sum(axis=1)
    return t.div(acted.where(acted > 0, 1), axis=0)


# --- ghosts ------------------------------------------------------------------------------------
def load_ghosts(path: str | Path, update: str | int = "latest") -> pd.DataFrame:
    """One row per pet in a saved ghost pool: run, update, ghost, round, source, group, slot, name,
    attack, health, level, perk, tier. `path`: a ghosts/*.jsonl file or a run dir (then `update`
    picks the snapshot: "latest" = ghosts/latest.jsonl, "all" = every snapshot, or a number)."""
    path = Path(path)
    if path.is_dir():
        if update == "all":
            return pd.concat([load_ghosts(p) for _, p in ghost_files(path)] or [_empty_ghosts()], ignore_index=True)
        path = path / "ghosts" / ("latest.jsonl" if update == "latest" else f"update_{int(update):04d}.jsonl")
    if not path.exists():
        return _empty_ghosts()
    header, ghosts = GhostPool.read(path)
    run, upd = header.get("run", path.parent.parent.name), header.get("update", _update_of(path))
    rows = []
    for i, (group, g) in enumerate(ghosts):
        for slot, p in enumerate(team_to_dict(g.team)["pets"]):
            rows.append({"run": run, "update": upd, "ghost": i, "round": g.round, "source": g.source,
                         "group": group, "slot": slot,
                         **{k: p.get(k) for k in ("name", "attack", "health", "level", "perk", "tier")}})
    return pd.DataFrame(rows, columns=_GHOST_COLS)


_GHOST_COLS = ["run", "update", "ghost", "round", "source", "group", "slot", "name", "attack", "health",
               "level", "perk", "tier"]


def _empty_ghosts() -> pd.DataFrame:
    return pd.DataFrame(columns=_GHOST_COLS)


def ghost_teams(ghost_pets: pd.DataFrame) -> pd.DataFrame:
    """One row per ghost (team) from `load_ghosts`: round, source, group, size, strength, mean level,
    composition."""
    if ghost_pets.empty:
        return pd.DataFrame(columns=["run", "update", "ghost", "round", "source", "group", "size", "strength",
                                     "mean_level", "composition"])
    g = ghost_pets.groupby(["run", "update", "ghost", "round", "source", "group"])
    return g.agg(
        size=("name", "size"),
        strength=("attack", lambda s: int(s.sum() + ghost_pets.loc[s.index, "health"].sum())),
        mean_level=("level", "mean"),
        composition=("name", lambda s: "+".join(sorted(s))),
    ).reset_index()

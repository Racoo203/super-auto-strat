"""Collected data and its reuse: structured battle records, saved ghost pools, analysis loaders, the
HTML report, logged rollouts, battle datasets, distillation and warm starts."""

import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")
pd = pytest.importorskip("pandas")

from agents.ppo import ExperimentConfig, load_checkpoint, train  # noqa: E402
from agents.ppo.analysis.tables import load_ghosts, load_run, parse_team_text  # noqa: E402
from agents.ppo.analysis.datasets import export_battles, load_rollouts, simulate_battles  # noqa: E402
from agents.ppo.analysis.distill import distill  # noqa: E402
from agents.ppo.analysis.report import build  # noqa: E402
from sap.env import ACTIONS, SapEnv  # noqa: E402
from sap.ghosts import IMPORTED_SOURCE, Ghost, GhostOpponent, GhostPool  # noqa: E402
from sap.game import Game  # noqa: E402
from sap.perks import PERKS  # noqa: E402
from sap.pets import make_pet  # noqa: E402
from sap.serialize import pet_from_dict, pet_to_dict, team_from_dict, team_to_dict  # noqa: E402
from sap.team import Team  # noqa: E402


def tiny_cfg(tmp_path, **kw):
    base = dict(
        n_envs=2, n_steps=16, n_updates=2, minibatch_size=16, hidden=(16,), async_envs=False,
        eval_every=1, eval_episodes=2, checkpoint_every=0, runs_dir=str(tmp_path),
    )
    return ExperimentConfig.from_flat({**base, **kw})


def a_team():
    sloth = make_pet("Sloth", level=2)
    sloth.perk = PERKS["Honey"]
    sloth.buff(attack=3)
    sloth.state["copied"] = ("Ant", 1)
    return Team("Agent", [make_pet("Ant"), sloth])


# --- structured data ---------------------------------------------------------------------
def test_pet_and_team_round_trip_through_json():
    team = a_team()
    back = team_from_dict(json.loads(json.dumps(team_to_dict(team))))
    assert [p.name for p in back] == ["Ant", "Sloth"]
    for a, b in zip(team, back):
        assert pet_to_dict(a) == pet_to_dict(b)
    assert back[1].perk is PERKS["Honey"] and back[1].state["copied"] == ("Ant", 1)
    d = pet_to_dict(team[1])
    assert (d["attack"], d["level"], d["perk"]) == (team[1].attack, 2, "Honey")
    assert pet_from_dict(d).attack == team[1].attack


def test_battle_record_carries_both_teams():
    env = SapEnv()
    env.reset(seed=0)
    env.step(0)  # buy a pet
    _, _, _, _, info = env.step(len(ACTIONS) - 1)  # end turn -> battle
    rec = info["battle_record"]
    assert rec["round"] == 1
    assert [p["name"] for p in rec["team"]["pets"]] and rec["opponent_team"]["pets"]
    assert rec["opponent_source"] == -1


def test_parse_team_text_reads_rendered_teams():
    text = str(a_team())
    pets = parse_team_text(text)
    assert [p["name"] for p in pets] == ["Ant", "Sloth"]
    assert pets[1]["level"] == 2 and pets[1]["perk"] == "Honey" and pets[1]["attack"] == a_team()[1].attack


# --- ghost pools ---------------------------------------------------------------------------
def test_pool_save_load_keeps_groups(tmp_path):
    rng = random.Random(0)
    pool = GhostPool(recent_per_round=2, history_per_round=2)
    pool.add([Ghost(a_team(), 1, source=s % 2) for s in range(4)], rng)  # 2 recent, 2 history
    pool.add([Ghost(a_team(), 2, source=IMPORTED_SOURCE)], rng, frozen=True)
    path = pool.save(tmp_path / "pool.jsonl", run="x", update=3)
    back = GhostPool.load(path)
    assert [back.count(g) for g in ("recent", "history", "frozen")] == [2, 2, 1]
    header, _ = GhostPool.read(path)
    assert header["run"] == "x" and header["update"] == 3


def test_frozen_ghosts_are_never_evicted_and_sampled_on_demand(tmp_path):
    rng = random.Random(0)
    pool = GhostPool(recent_per_round=1, history_per_round=0)
    src = GhostPool()
    src.add([Ghost(a_team(), 1, source=0)], rng)
    src.save(tmp_path / "old.jsonl")
    assert pool.import_frozen(tmp_path / "old.jsonl", rng) == 1
    for _ in range(5):
        pool.add([Ghost(Team("t", [make_pet("Fish")]), 1, source=0)], rng)
    assert pool.count("frozen") == 1
    opp = GhostOpponent(pool, frozen_prob=1.0)
    game = Game(seed=0)
    game.start("Agent")
    assert opp(game) is not None and opp.last_source == IMPORTED_SOURCE
    assert GhostOpponent(pool)(game) and pool.sample(1, rng).source == 0  # default: recent first


# --- training writes everything ------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runs")
    cfg = tiny_cfg(tmp, n_policies=2, log_rollouts_every=1)
    result = train(cfg, "data", log_fn=None)
    return cfg, result.run_dir


def test_training_saves_replays_of_every_kind_ghosts_and_rollouts(trained):
    _, run = trained
    for sub in ("replays", "replays/vs_ghosts", "replays/h2h_p0_vs_p1"):
        assert sorted(p.name for p in (run / sub).glob("update_*.jsonl")) == ["update_0000.jsonl", "update_0001.jsonl"]
    assert (run / "ghosts" / "latest.jsonl").exists() and len(list((run / "ghosts").glob("update_*.jsonl"))) == 2
    r = load_rollouts(run)
    assert r["obs"].shape[:3] == (2, 16, 2) and r["masks"].dtype == bool
    assert r["masks"].shape[-1] == len(ACTIONS) and r["seat_policy"].tolist() == [[0, 1], [0, 1]]
    # each stored action was legal under its stored mask
    a = r["actions"]
    assert np.take_along_axis(r["masks"], a[..., None].astype(int), -1).all()


def test_resume_restores_the_ghost_pool(trained, tmp_path):
    cfg, run = trained
    logs = []
    train(cfg.with_flat(n_updates=3, log_rollouts_every=0), "data", log_fn=logs.append, resume=True)
    assert any(line.startswith("restored ") for line in logs)


def test_ghosts_from_loads_frozen_opponents_and_a_fixed_benchmark(trained, tmp_path):
    _, run = trained
    logs = []
    result = train(tiny_cfg(tmp_path, ghosts_from=(str(run),)), "importer", log_fn=logs.append)
    assert any(line.startswith("imported ") for line in logs)
    m = [json.loads(line) for line in (result.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert any("eval/vs_imported/battle_win_rate" in x for x in m)
    assert (result.run_dir / "replays" / "vs_imported").is_dir()
    assert (load_ghosts(result.run_dir)["source"] == IMPORTED_SOURCE).any()


def test_loaders_and_report(trained, tmp_path):
    _, run = trained
    d = load_run(run)
    assert set(d.games["kind"]) == {"random", "vs_ghosts", "h2h_p0_vs_p1"}
    assert len(d.battles) == d.games[["wins", "losses", "draws"]].sum().sum()
    assert not d.pets.empty and {"name", "attack", "level"} <= set(d.pets.columns)
    page = build([run])
    for heading in ("Overview", "Learning curves", "Win rate by round", "the meta", "action mix",
                    "ghost pool", "Policies"):
        assert heading in page, heading
    assert page.count("<img") >= 8


def test_battle_dataset_and_simulation(trained):
    _, run = trained
    sim = simulate_battles(run / "ghosts" / "latest.jsonl", 20)
    assert len(sim) == 20 and set(sim["outcome"]) <= {"win", "loss", "draw"}
    df = export_battles([run], simulate=10)
    assert {"t1_name", "o5_level", "outcome", "round"} <= set(df.columns)
    assert (df["kind"] == "simulated").sum() == 10


# --- reuse: distillation, warm start ------------------------------------------------------------------
def test_distill_lowers_kl_and_its_student_warm_starts_ppo(trained, tmp_path):
    _, run = trained
    teacher = run / "checkpoints" / "latest.pt"
    student_cfg = tiny_cfg(tmp_path, hidden=(8,), lr=1e-2, n_steps=32, n_epochs=4, eval_every=0)
    res = distill(teacher, student_cfg, "student", iters=4, log_fn=None)
    kl = pd.read_json(res.run_dir / "metrics.jsonl", lines=True)["distill/kl"]
    assert kl.iloc[-1] < kl.iloc[0]
    _, cfg, _ = load_checkpoint(res.run_dir / "checkpoints" / "latest.pt")
    assert cfg.run.hidden == (8,)

    off = distill(teacher, student_cfg.with_flat(n_envs=2), "offline", iters=2, from_rollouts=run, log_fn=None)
    assert (off.run_dir / "checkpoints" / "latest.pt").exists()

    logs = []
    ft = train(tiny_cfg(tmp_path, hidden=(8,), n_updates=1, eval_every=0,
                        init_from=str(res.run_dir / "checkpoints" / "latest.pt")), "ft", log_fn=logs.append)
    assert any(line.startswith("weights from") for line in logs)
    with pytest.raises(ValueError, match="distill"):
        train(tiny_cfg(tmp_path, hidden=(32,), n_updates=1, eval_every=0, init_from=str(teacher)), "bad", log_fn=None)
    assert ft.run_dir.exists()

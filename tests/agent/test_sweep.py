"""The sweep runner (agents/ppo/cli/sweep.py) and the capacity sweep it was written for."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("torch")

import agents.ppo.sweep as sweep_mod  # noqa: E402
from agents.ppo.config import ConfigError, load_config  # noqa: E402
from agents.ppo.experiments import ConfigMismatchError, load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAPACITY = ROOT / "configs" / "sweeps" / "capacity.yaml"
ENTITY = ROOT / "configs" / "sweeps" / "entity.yaml"


@pytest.fixture
def tiny(tmp_path):
    """A sweep file with one tiny MLP and one tiny SimBa, two seeds."""
    path = tmp_path / "tiny.yaml"
    path.write_text(f"""
run: {{n_envs: 2, n_updates: 2, async_envs: false, checkpoint_every: 0, runs_dir: '{(tmp_path / "runs").as_posix()}'}}
ppo: {{n_steps: 8, minibatch_size: 8}}
selfplay: {{opponent: random}}
eval: {{every: 1, episodes: 1, benchmark: '{(ROOT / "benchmarks" / "bench-v1.jsonl").as_posix()}'}}
sweep:
  seeds: [1, 2]
  variants:
    mlp-8-8: {{run: {{hidden: [8, 8]}}}}
    simba-8x2: {{run: {{arch: simba, hidden: [8, 8]}}}}
""", encoding="utf-8")
    return path


def test_the_capacity_sweep_compares_networks_at_equal_env_steps():
    runs = sweep_mod.plan(CAPACITY)
    assert len(runs) == 24 and len({r.name for r in runs}) == 24
    assert {r.seed for r in runs} == {1, 2, 3}
    nets = {r.variant: (r.cfg.run.arch, r.cfg.run.hidden) for r in runs}
    assert set(nets.values()) == {
        ("mlp", (256, 256)), ("mlp", (512, 512)), ("mlp", (1024, 512)), ("mlp", (2048, 1024, 512)),
        ("simba", (256,) * 2), ("simba", (256,) * 4), ("simba", (512,) * 2), ("simba", (512,) * 4)}
    # nothing but the network and the seed differs
    same = {str(r.cfg.with_flat(arch="mlp", hidden=(1,), seed=0).to_dict()) for r in runs}
    assert len(same) == 1 and runs[0].cfg.eval.benchmark and runs[0].cfg.selfplay.opponent == "ghosts"
    load_config(CAPACITY)  # run.py reads it too, ignoring sweep:


def test_the_entity_sweep_adds_the_entity_network_to_the_capacity_sweep():
    runs, capacity = sweep_mod.plan(ENTITY), sweep_mod.plan(CAPACITY)
    ours = [r for r in runs if r.cfg.run.arch == "entity"]
    assert [(r.variant, r.seed, r.cfg.run.hidden) for r in ours] == [("entity-128x2", s, (128, 128)) for s in (1, 2, 3)]
    # the other variants are the capacity sweep's, with the same fixed settings and env steps
    assert [(r.variant, r.seed, r.cfg) for r in runs if r not in ours] == [(r.variant, r.seed, r.cfg) for r in capacity]
    assert ours[0].cfg.with_flat(arch="mlp", hidden=(256, 256)) == capacity[0].cfg


def test_plan_filters_overrides_and_refuses_mistakes(tiny):
    (run,) = sweep_mod.plan(tiny, ["run.n_updates=7"], only=["simba-8x2"], seeds=[5])
    assert (run.name, run.cfg.run.seed, run.cfg.run.n_updates, run.cfg.run.arch) == ("tiny-simba-8x2-s5", 5, 7, "simba")
    for overrides, only, match in [
        (["run.hidden=[4]"], None, "sweep sets"), (["run.seed=3"], None, "sweep sets"), ((), ["nope"], "no variant")]:
        with pytest.raises(ConfigError, match=match):
            sweep_mod.plan(tiny, overrides, only)
    tiny.write_text("sweep: {seeds: [1], variants: {a: {run: {hiden: [4]}}}}", encoding="utf-8")
    with pytest.raises(ConfigError, match="hiden"):
        sweep_mod.plan(tiny)
    tiny.write_text("run: {seed: 1}", encoding="utf-8")
    with pytest.raises(ConfigError, match="sweep"):
        sweep_mod.plan(tiny)


def test_sweep_trains_skips_finished_runs_and_survives_a_crash(tiny, tmp_path, monkeypatch):
    real, calls = sweep_mod.train, []

    def fake(cfg, name, **kw):
        calls.append(name)
        if name == "tiny-mlp-8-8-s2" and len(calls) == 2:
            raise RuntimeError("boom")
        return real(cfg, name, **kw)

    monkeypatch.setattr(sweep_mod, "train", fake)
    storage = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    runs = sweep_mod.plan(tiny)
    assert sweep_mod.sweep(runs, storage, log_fn=lambda _: None, dry_run=True) == [] and not calls
    assert sweep_mod.sweep(runs, storage, log_fn=lambda _: None) == ["tiny-mlp-8-8-s2"]
    assert [r.done() for r in runs] == [True, False, True, True]
    assert sweep_mod.sweep(runs, storage, log_fn=lambda _: None) == []
    assert calls[4:] == ["tiny-mlp-8-8-s2"]  # only the one that crashed
    df = load_runs(storage, sweep_mod.SWEEP_STUDY)
    assert set(df["user_attrs_variant"]) == {"mlp-8-8", "simba-8x2"}

    with pytest.raises(ConfigMismatchError, match="ppo.lr"):
        sweep_mod.sweep(sweep_mod.plan(tiny, ["ppo.lr=0.1"]), storage, log_fn=lambda _: None)


def test_the_capacity_report_reads_the_sweep_and_lists_what_is_missing(tiny, tmp_path):
    spec = importlib.util.spec_from_file_location("capacity_report", ROOT / "scripts" / "capacity_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)

    runs = sweep_mod.plan(tiny)
    with pytest.raises(SystemExit, match="no usable runs"):
        report.build(runs, tmp_path / "out", log_fn=lambda _: None)
    sweep_mod.sweep([r for r in runs if r.name != "tiny-mlp-8-8-s2"], f"sqlite:///{(tmp_path / 'o.db').as_posix()}",
                    log_fn=lambda _: None)
    logs = []
    s = report.build(runs, tmp_path / "out", log_fn=logs.append)
    assert any("tiny-mlp-8-8-s2" in line for line in logs)
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "win_rate_vs_params.png", "win_rate_vs_time.png", "diag_curves.png", "summary.csv"}
    assert dict(zip(s["variant"], s["seeds"])) == {"mlp-8-8": 1, "simba-8x2": 2}
    assert s["win_rate"].between(0, 1).all() and (s["train_hours"] > 0).all() and (s["params"] > 0).all()

    # the same runs against a longer target are unfinished: left out unless partial
    longer = sweep_mod.plan(tiny, ["run.n_updates=9"])
    assert report.collect(longer)[0] == {}
    assert set(report.collect(longer, partial=True)[0]) == {"mlp-8-8", "simba-8x2"}

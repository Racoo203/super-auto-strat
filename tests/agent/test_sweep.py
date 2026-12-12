"""The sweep runner (agents/ppo/cli/sweep.py) and the capacity sweep it was written for."""

from pathlib import Path

import pytest

pytest.importorskip("torch")

import agents.ppo.sweep as sweep_mod  # noqa: E402
from agents.ppo.config import ConfigError, load_config  # noqa: E402
from agents.ppo.experiments import ConfigMismatchError, load_runs  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAPACITY = ROOT / "configs" / "sweeps" / "capacity.yaml"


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

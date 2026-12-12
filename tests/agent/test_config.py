"""Experiment configuration (agents/ppo/config.py): the grouped dataclasses, the old flat format,
and the env settings reaching every SapEnv a run creates."""

from dataclasses import fields
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from agents.ppo import ExperimentConfig, load_checkpoint, save_checkpoint, train  # noqa: E402
from agents.ppo.config import FLAT_KEYS, GROUPS, ConfigError, load_config, to_yaml  # noqa: E402
from tests.agent.test_tracking import tiny_cfg, tiny_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# --- groups and the flat format ------------------------------------------------------
def test_flat_keys_cover_every_field_exactly_once():
    paths = {f"{g}.{f.name}" for g, klass in GROUPS.items() for f in fields(klass)}
    assert sorted(FLAT_KEYS.values()) == sorted(paths)  # every leaf, none twice


def test_flat_and_nested_round_trip():
    cfg = ExperimentConfig.from_flat(lr=1e-4, eval_every=7, hidden=[32, 16], ghosts_from=["a"], max_rounds=12)
    assert (cfg.ppo.lr, cfg.eval.every, cfg.run.hidden, cfg.selfplay.ghosts_from, cfg.env.max_rounds) == (
        1e-4, 7, (32, 16), ("a",), 12)
    assert ExperimentConfig.from_flat(cfg.to_flat()) == cfg
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.with_flat(n_updates=3).run.n_updates == 3 and cfg.run.n_updates == ExperimentConfig().run.n_updates
    with pytest.raises(TypeError):
        cfg.with_flat(not_a_field=1)


def test_pbt_group_round_trips_and_takes_overrides():
    cfg = load_config(None, ["pbt.enabled=true", "pbt.genes=[lr,clip_eps]", "pbt.bounds.lr=[1e-6,1e-2]"])
    assert cfg.pbt.enabled and cfg.pbt.genes == ("lr", "clip_eps") and cfg.pbt.perturb_factors == (0.8, 1.2)
    assert cfg.pbt.bounds["lr"] == [1e-6, 1e-2] and cfg.pbt.bounds["gae_lambda"] == [0.8, 0.999]
    assert ExperimentConfig.from_flat(cfg.to_flat()) == cfg
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.to_flat()["pbt_interval"] == 50
    assert ExperimentConfig.from_dict({"run": {"n_envs": 4}}).pbt.enabled is False  # older nested configs


def test_dqn_group_round_trips_and_is_missing_from_older_configs(tmp_path):
    from agents.ppo.experiments import check_resume_config

    cfg = load_config(None, ["dqn.lr=3e-4", "dqn.n_step=2"])
    assert (cfg.dqn.lr, cfg.dqn.n_step, cfg.ppo.lr) == (3e-4, 2, ExperimentConfig().ppo.lr)
    assert ExperimentConfig.from_flat(cfg.to_flat()) == cfg and ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.to_flat()["dqn_lr"] == 3e-4 and ExperimentConfig.from_flat(dqn_batch_size=8).dqn.batch_size == 8
    # a run started before the group existed resumes with the same settings
    (tmp_path / "config.yaml").write_text(to_yaml(ExperimentConfig()).split("dqn:")[0], encoding="utf-8")
    assert check_resume_config(tmp_path, ExperimentConfig()) == {}


@pytest.mark.parametrize("bad", ["n_step=0", "lr=0", "batch_size=0", "epsilon_end=1.5", "epsilon_start=0.01",
                                 "epsilon_decay_steps=-1", "target_update_every=0"])
def test_dqn_settings_are_validated(bad):
    with pytest.raises(ConfigError, match="dqn"):
        load_config(None, [f"dqn.{bad}"])


def test_epsilon_falls_linearly_then_stays():
    dqn = ExperimentConfig.from_flat(dqn_epsilon_start=1.0, dqn_epsilon_end=0.1, dqn_epsilon_decay_steps=100).dqn
    assert [dqn.epsilon_at(s) for s in (0, 50, 100, 5000)] == pytest.approx([1.0, 0.55, 0.1, 0.1])


def test_an_old_flat_cfg_dict_loads_and_ignores_removed_fields():
    old = {"lr": 3e-4, "n_envs": 4, "eval_every": 10, "benchmark": "b.jsonl", "hidden": [64], "gone_field": 1}
    cfg = ExperimentConfig.from_dict(old)
    assert (cfg.ppo.lr, cfg.run.n_envs, cfg.eval.every, cfg.eval.benchmark, cfg.run.hidden) == (
        3e-4, 4, 10, "b.jsonl", (64,))
    assert cfg.env == ExperimentConfig().env  # not in old files: SapEnv's defaults


def test_gamma_mode_defaults_to_round_and_old_saved_configs_load_as_step():
    assert ExperimentConfig().ppo.gamma_mode == "round"
    assert ExperimentConfig.from_flat(lr=1e-4).ppo.gamma_mode == "round"  # no saved gamma: defaults
    # saved before gamma_mode existed: a stored gamma, no gamma_mode -> the per-step discount
    assert ExperimentConfig.from_dict({"lr": 3e-4, "gamma": 0.99}).ppo.gamma_mode == "step"
    old_nested = ExperimentConfig().to_dict()
    del old_nested["ppo"]["gamma_mode"]
    cfg = ExperimentConfig.from_dict(old_nested)
    assert cfg.ppo.gamma_mode == "step" and cfg.ppo.gamma == ExperimentConfig().ppo.gamma
    new = ExperimentConfig.from_flat(gamma_mode="round", gamma=0.9)
    assert ExperimentConfig.from_dict(new.to_dict()) == new  # a saved gamma_mode is kept


def test_gamma_mode_is_validated():
    with pytest.raises(ConfigError, match="gamma_mode"):
        load_config(None, ["ppo.gamma_mode=turn"])
    with pytest.raises(ValueError, match="gamma_mode"):
        ExperimentConfig.from_flat(gamma_mode="turn")


def test_algo_defaults_to_ppo_round_trips_and_is_validated():
    assert ExperimentConfig().ppo.algo == "ppo"
    old_nested = ExperimentConfig().to_dict()
    del old_nested["ppo"]["algo"]  # saved before algo existed
    assert ExperimentConfig.from_dict(old_nested).ppo.algo == "ppo"
    cfg = ExperimentConfig.from_flat(algo="a2c")
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg and ExperimentConfig.from_flat(cfg.to_flat()) == cfg
    with pytest.raises(ConfigError, match="ppo.algo"):
        load_config(None, ["ppo.algo=sarsa"])
    with pytest.raises(ValueError, match="ppo.algo"):
        ExperimentConfig.from_flat(algo="sarsa")


def test_effective_params_force_what_defines_each_algo():
    def eff(algo):
        p = ExperimentConfig.from_flat(algo=algo, n_epochs=4, minibatch_size=64, gae_lambda=0.9, lr=1e-4).ppo.effective()
        assert p.lr == 1e-4 and p.algo == algo  # the rest is kept
        return p.n_epochs, p.minibatch_size, p.gae_lambda

    assert eff("ppo") == (4, 64, 0.9)
    assert eff("a2c") == (1, 0, 0.9)
    assert eff("reinforce") == (1, 0, 1.0)


def test_an_old_flat_checkpoint_loads(tmp_path):
    path = save_checkpoint(tmp_path / "c.pt", tiny_model(), None, ExperimentConfig.from_flat(hidden=(16,)), update=0)
    ckpt = torch.load(path, weights_only=False)
    ckpt["cfg"] = {"lr": 1e-3, "hidden": [16], "n_policies": 2}  # what checkpoints held before the split
    torch.save(ckpt, path)
    _, cfg, _ = load_checkpoint(path, device="cpu")
    assert (cfg.ppo.lr, cfg.run.hidden, cfg.selfplay.n_policies) == (1e-3, (16,), 2)


# --- EnvConfig reaches every env ------------------------------------------------------
def test_env_config_reaches_training_and_evaluation_envs(tmp_path, monkeypatch):
    import importlib

    train_mod = importlib.import_module("agents.ppo.train")  # `agents.ppo.train` the attribute is the function
    seen = []
    real_vec, real_eval = train_mod.make_vec_env, train_mod.evaluate

    def vec(*a, **kw):
        seen.append(("train", kw))
        return real_vec(*a, **kw)

    def ev(*a, env_kwargs=None, **kw):
        seen.append(("eval", env_kwargs))
        return real_eval(*a, env_kwargs=env_kwargs, **kw)

    monkeypatch.setattr(train_mod, "make_vec_env", vec)
    monkeypatch.setattr(train_mod, "evaluate", ev)
    cfg = tiny_cfg(tmp_path, n_updates=1, eval_every=1, max_rounds=5, win_reward=2.0)
    train(cfg, "env", log_fn=None, env_kwargs={"draw_reward": 0.5})
    kinds = {k for k, _ in seen}
    assert kinds == {"train", "eval"}
    for _, kw in seen:
        assert kw["max_rounds"] == 5 and kw["win_reward"] == 2.0 and kw["draw_reward"] == 0.5


# --- YAML files and precedence --------------------------------------------------------
def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_precedence_defaults_files_experiment_trial_overrides(tmp_path):
    _write(tmp_path / "base.yaml", "run: {seed: 1, n_updates: 10}\nppo: {lr: 1.0e-3, n_epochs: 3, clip_eps: 0.3}\n")
    _write(tmp_path / "mid.yaml", "defaults: [base.yaml]\nppo: {n_epochs: 5}\neval: {every: 9}\n")
    exp = _write(tmp_path / "exp" / "x.yaml",
                 "defaults:\n  - ../mid.yaml\nrun: {n_updates: 20}\nppo: {lr: 2.0e-3, entropy_coef: 0.03}\n")
    cfg = load_config(exp, ["ppo.entropy_coef=0.04", "run.hidden=[8,4]"],
                      trial_params={"lr": 5e-4, "clip_eps": 0.15, "entropy_coef": 0.02})
    d = ExperimentConfig()
    assert cfg.ppo.gamma == d.ppo.gamma            # dataclass default
    assert cfg.run.seed == 1                       # defaults file of a defaults file
    assert cfg.ppo.n_epochs == 5 and cfg.eval.every == 9  # a defaults file beats its own defaults
    assert cfg.run.n_updates == 20                 # the experiment file beats its defaults
    assert cfg.ppo.lr == 5e-4 and cfg.ppo.clip_eps == 0.15  # --from-trial beats every file
    assert cfg.ppo.entropy_coef == 0.04            # an override beats the trial
    assert cfg.run.hidden == (8, 4)
    assert load_config() == d and load_config(None, ["eval.every=3"]).eval.every == 3


def test_unknown_keys_bad_types_and_cycles_are_errors(tmp_path):
    with pytest.raises(ConfigError, match=r"now ppo.lr"):
        load_config(_write(tmp_path / "flat.yaml", "lr: 1.0e-4\n"))
    with pytest.raises(ConfigError, match=r"eval.eval_every \(did you mean eval.every\?\)"):
        load_config(_write(tmp_path / "leaf.yaml", "eval: {eval_every: 3}\n"))
    with pytest.raises(ConfigError, match="did you mean ppo.lr"):
        load_config(None, ["run.lr=1e-4"])
    with pytest.raises(ConfigError, match="group.key=value"):
        load_config(None, ["--lr"])
    with pytest.raises(ConfigError, match="overrides"):
        load_config(None, ["run.n_updates=lots"])
    with pytest.raises(ConfigError, match="from-trial"):
        load_config(None, trial_params={"nope": 1})
    _write(tmp_path / "a.yaml", "defaults: [b.yaml]\n")
    _write(tmp_path / "b.yaml", "defaults: [a.yaml]\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "a.yaml")
    with pytest.raises(ConfigError, match="no config file"):
        load_config(_write(tmp_path / "c.yaml", "defaults: [missing.yaml]\n"))


# --- the saved config and --resume ---------------------------------------------------
def test_resume_refuses_a_changed_config_unless_forced(tmp_path):
    from agents.ppo.experiments import ConfigMismatchError, check_resume_config, load_run_config

    cfg = ExperimentConfig.from_flat(lr=1e-4, hidden=(16,))
    (tmp_path / "config.yaml").write_text(to_yaml(cfg), encoding="utf-8")
    assert load_run_config(tmp_path) == cfg
    assert check_resume_config(tmp_path, cfg) == {}
    assert check_resume_config(tmp_path, cfg.with_flat(n_updates=9, allow_engine_mismatch=True)) == {}  # may change
    changed = cfg.with_flat(lr=2e-4, hidden=(8,))
    with pytest.raises(ConfigMismatchError, match=r"ppo.lr: 0.0001 -> 0.0002") as e:
        check_resume_config(tmp_path, changed)
    assert "run.hidden: (16,) -> (8,)" in str(e.value)
    logs = []
    assert set(check_resume_config(tmp_path, changed, force=True, log_fn=logs.append)) == {"ppo.lr", "run.hidden"}
    assert "--force" in logs[0]
    assert check_resume_config(tmp_path / "new-run", changed) == {}  # nothing saved yet: a fresh run


def test_an_old_run_dir_with_a_flat_config_json(tmp_path):
    import json

    from agents.ppo.experiments import check_resume_config, load_run_config
    from agents.ppo.evaluation.validate import run_objective

    (tmp_path / "config.json").write_text(json.dumps({"lr": 1e-4, "benchmark": "b.jsonl", "eval_every": 3}))
    cfg = load_run_config(tmp_path)
    assert (cfg.ppo.lr, cfg.eval.benchmark, cfg.eval.every) == (1e-4, "b.jsonl", 3)
    assert run_objective(tmp_path) == "eval/bench/win_rate"
    assert check_resume_config(tmp_path, cfg) == {}  # resuming an old run with the same settings is fine


def test_repo_configs_load():
    cfg = load_config(ROOT / "configs" / "experiments" / "baseline-selfplay.yaml")
    assert cfg.eval.benchmark == "benchmarks/bench-v1.jsonl" and cfg.run.n_updates == 5000
    assert (ROOT / cfg.eval.benchmark).exists()
    tune = load_config(ROOT / "configs" / "tune" / "ppo-core.yaml")  # its search: section is skipped
    assert (tune.run.n_updates, tune.eval.every, tune.eval.benchmark) == (200, 20, cfg.eval.benchmark)


@pytest.mark.parametrize("algo", ["reinforce", "a2c"])
def test_policy_gradient_configs_differ_from_the_ppo_baseline_only_in_the_update_rule(algo):
    from agents.ppo.experiments import config_diff

    experiments = ROOT / "configs" / "experiments"
    base, cfg = load_config(experiments / "baseline-selfplay.yaml"), load_config(experiments / f"{algo}.yaml")
    diff = {"ppo.algo", "ppo.n_epochs", "ppo.minibatch_size"} | ({"ppo.gae_lambda"} if algo == "reinforce" else set())
    assert cfg.ppo.algo == algo and set(config_diff(base, cfg)) == diff
    assert cfg.ppo.effective() == cfg.ppo  # the file states what the algo forces

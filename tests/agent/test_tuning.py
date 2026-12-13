"""The tuning workflow: the objective, surviving Optuna storage errors, run.py hyperparameter flags,
tune.py and validate.py."""

import pytest

torch = pytest.importorskip("torch")
optuna = pytest.importorskip("optuna")

from agents.ppo import ExperimentConfig, Run, load_checkpoint, load_metrics, load_runs, train  # noqa: E402
from agents.ppo.experiments import load_run_config  # noqa: E402
from tests.agent.test_tracking import tiny_cfg  # noqa: E402


def sqlite(tmp_path, name="optuna.db"):
    return f"sqlite:///{tmp_path.as_posix()}/{name}"


def tune_study(tmp_path, values=(0.6, 0.8)):
    """A ppo-tune study in tmp_path/optuna.db with COMPLETE trials carrying the tuned params, plus a
    fixed n_updates like record_config adds (which --from-trial must not copy)."""
    from agents.ppo.cli.tune import TUNED_PARAMS

    storage = sqlite(tmp_path)
    study = optuna.create_study(study_name="ppo-tune", storage=storage, direction="maximize")
    dists = {
        "lr": optuna.distributions.FloatDistribution(1e-5, 1e-3, log=True),
        "entropy_coef": optuna.distributions.FloatDistribution(0.0, 0.05),
        "clip_eps": optuna.distributions.FloatDistribution(0.1, 0.3),
        "gae_lambda": optuna.distributions.FloatDistribution(0.9, 0.99),
        "n_epochs": optuna.distributions.IntDistribution(2, 8),
        "n_updates": optuna.distributions.IntDistribution(200, 200),
    }
    assert set(TUNED_PARAMS) <= set(dists)
    for i, v in enumerate(values):
        params = {"lr": 1e-4 * (i + 1), "entropy_coef": 0.02, "clip_eps": 0.15, "gae_lambda": 0.93,
                  "n_epochs": 2 + i, "n_updates": 200}
        study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=v))
    return storage


# --- the objective ---------------------------------------------------------------------------

def test_objective_without_a_benchmark_is_eval_battle_win_rate_and_best_pt_follows_it(tmp_path):
    from agents.ppo.train import objective_for

    cfg = tiny_cfg(tmp_path, n_updates=4, eval_every=1, checkpoint_every=0)
    OBJECTIVE = objective_for(cfg)
    assert OBJECTIVE == "eval/battle_win_rate"
    with pytest.warns(UserWarning, match="no benchmark set"):
        result = train(cfg, "obj", log_fn=None)
    m = load_metrics(result.run_dir)
    curve = m[OBJECTIVE].dropna()
    assert len(curve) == 4 and "eval/win_rate" in m.columns  # win_rate is still logged
    assert result.best_objective == pytest.approx(curve.max())
    row = load_runs(runs_dir=str(tmp_path)).iloc[-1]
    assert row["value"] == pytest.approx(curve.max()) and row["user_attrs_objective"] == OBJECTIVE
    first_best = int(curve.idxmax())  # best.pt is saved on strictly greater: the first maximum
    _, _, best = load_checkpoint(result.run_dir / "checkpoints" / "best.pt", device="cpu")
    assert best["update"] == first_best and best[OBJECTIVE] == pytest.approx(curve.max())
    assert row["user_attrs_best_update"] == first_best


def test_default_eval_episodes_is_large_enough_to_rank_trials():
    assert ExperimentConfig().eval.episodes >= 50


# --- tracking failures never stop training ----------------------------------------------------

def test_deleting_the_study_mid_run_does_not_stop_training(tmp_path, caplog):
    """The update-99 crash: the study was deleted in optuna-dashboard while the run wrote to it."""
    from agents.ppo.experiments import default_storage

    lines = []

    def log_fn(line):
        lines.append(line)
        if len(lines) == 2:  # right after update 0 (the first line is the run header)
            optuna.delete_study(study_name="ppo", storage=default_storage(tmp_path))

    cfg = tiny_cfg(tmp_path, n_updates=4, eval_every=1, checkpoint_every=0)
    with caplog.at_level("WARNING", logger="agents.ppo.experiments"):
        result = train(cfg, "deleted", log_fn=log_fn)
    assert list(load_metrics(result.run_dir).index) == [0, 1, 2, 3]
    _, _, latest = load_checkpoint(result.run_dir / "checkpoints" / "latest.pt", device="cpu")
    assert latest["update"] == 3
    assert (result.run_dir / "checkpoints" / "best.pt").exists() and result.best_objective is not None
    assert "training continues" in caplog.text


def test_storage_guard_never_swallows_pruning(tmp_path):
    storage = sqlite(tmp_path, "t.db")
    study = optuna.create_study(storage=storage, pruner=optuna.pruners.ThresholdPruner(lower=0.5))
    with pytest.raises(optuna.TrialPruned):
        with Run(tiny_cfg(tmp_path), "pruned", storage=storage, trial=study.ask(), tensorboard=False) as run:
            run.report(0, 0.1, prune=True)


def test_interrupted_update_is_redone_on_resume(tmp_path, monkeypatch):
    """latest.pt records the last *finished* update, not the one cut off mid-rollout."""
    import importlib

    train_mod = importlib.import_module("agents.ppo.train")  # the package re-exports `train`, the function
    real, calls = train_mod.collect_rollout, []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 3:  # during update 2's rollout
            raise KeyboardInterrupt("simulated SIGTERM")
        return real(*a, **kw)

    cfg = tiny_cfg(tmp_path, n_updates=4, eval_every=0, checkpoint_every=0)
    monkeypatch.setattr(train_mod, "collect_rollout", flaky)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, "cut", log_fn=None)
    _, _, latest = load_checkpoint(tmp_path / "cut" / "checkpoints" / "latest.pt", device="cpu")
    assert latest["update"] == 1
    monkeypatch.setattr(train_mod, "collect_rollout", real)
    result = train(cfg, "cut", log_fn=None, resume=True)
    assert list(load_metrics(result.run_dir).index) == [0, 1, 2, 3]  # update 2 is not skipped


# --- run.py: --config, overrides, --from-trial ------------------------------------------------

def _args(*argv):
    from agents.ppo.cli.run import parse_args

    return parse_args(list(argv))


def test_run_overrides_reach_the_config(tmp_path):
    from agents.ppo.cli.run import build_config

    cfg = build_config(_args(
        "ppo.lr=3e-4", "ppo.entropy_coef=0.03", "--name", "x", "ppo.clip_eps=0.25", "ppo.gae_lambda=0.9",
        "ppo.n_epochs=6", "eval.episodes=7", "run.n_updates=10", f"run.runs_dir={tmp_path.as_posix()}",
    ))
    got = (cfg.ppo.lr, cfg.ppo.entropy_coef, cfg.ppo.clip_eps, cfg.ppo.gae_lambda, cfg.ppo.n_epochs, cfg.eval.episodes,
           cfg.run.n_updates)
    assert got == (3e-4, 0.03, 0.25, 0.9, 6, 7, 10)
    assert build_config(_args()) == ExperimentConfig()  # no --config, no overrides: the defaults
    for gone in (["--lr", "1e-4"], ["--updates=5"], ["--params-json", "{}"]):
        with pytest.raises(SystemExit, match="is gone"):
            _args(*gone)
    with pytest.raises(SystemExit, match="did you mean ppo.lr"):
        build_config(_args("run.lr=1e-4"))


def test_from_trial_beats_the_config_file_and_overrides_beat_both(tmp_path):
    from agents.ppo.cli.run import build_config

    tune_study(tmp_path)
    exp = tmp_path / "exp.yaml"
    exp.write_text(f"run: {{runs_dir: {tmp_path.as_posix()}, n_updates: 9}}\n"
                   "ppo: {lr: 9.0e-3, clip_eps: 0.11, n_epochs: 7}\neval: {every: 5}\n", encoding="utf-8")
    cfg = build_config(_args("--config", str(exp), "--from-trial", "ppo-tune:1", "ppo.n_epochs=8"))
    assert cfg.ppo.lr == pytest.approx(2e-4) and cfg.ppo.entropy_coef == pytest.approx(0.02)  # from the trial
    assert cfg.ppo.clip_eps == 0.15                       # the trial beats the file
    assert cfg.run.n_updates == 9 and cfg.eval.every == 5  # the trial's fixed n_updates=200 is not copied
    assert cfg.ppo.n_epochs == 8                          # an override beats both
    assert build_config(_args("run.hidden=[16]")).run.hidden == (16,)
    for bad in (["--from-trial", "ppo-tune:9"], ["--from-trial", "nope:0"], ["--from-trial", "ppo-tune"]):
        with pytest.raises(SystemExit):
            build_config(_args("--config", str(exp), *bad))


def test_from_trial_copies_the_params_the_trial_recorded_as_tuned(tmp_path):
    from agents.ppo.cli.run import build_config

    study = optuna.create_study(study_name="yaml-tune", storage=sqlite(tmp_path), direction="maximize")
    study.add_trial(optuna.trial.create_trial(
        params={"lr": 1e-4, "n_epochs": 3},
        distributions={"lr": optuna.distributions.FloatDistribution(1e-5, 1e-3, log=True),
                       "n_epochs": optuna.distributions.IntDistribution(3, 3)},
        user_attrs={"tuned_params": ["lr"]}, value=0.5,
    ))
    cfg = build_config(_args("--from-trial", "yaml-tune:0", f"run.runs_dir={tmp_path.as_posix()}"))
    assert cfg.ppo.lr == pytest.approx(1e-4)
    assert cfg.ppo.n_epochs == ExperimentConfig().ppo.n_epochs  # not in its tuned_params


def test_run_main_end_to_end_with_tuned_params(tmp_path, monkeypatch, capsys):
    import agents.ppo.cli.run as run_mod

    monkeypatch.setattr(run_mod.signal, "signal", lambda *a: None)  # leave pytest's SIGTERM alone
    tune_study(tmp_path)
    exp = tmp_path / "tiny.yaml"
    exp.write_text("run: {hidden: [16], async_envs: false, n_envs: 2}\nppo: {n_steps: 16, minibatch_size: 16}\n"
                   "eval: {every: 1, episodes: 1}\n", encoding="utf-8")
    argv = ["--config", str(exp), "--name", "final", f"run.runs_dir={tmp_path.as_posix()}", "run.n_updates=2",
            "--from-trial", "ppo-tune:0", "--resume"]
    run_mod.main(argv)
    saved = load_run_config(tmp_path / "final")
    assert (tmp_path / "final" / "config.yaml").exists() and not (tmp_path / "final" / "config.json").exists()
    assert saved.ppo.lr == pytest.approx(1e-4) and saved.ppo.n_epochs == 2 and saved.eval.episodes == 1
    runs = load_runs(runs_dir=str(tmp_path))
    assert runs.iloc[-1]["user_attrs_params_from_trial"] == "ppo-tune:0"
    assert runs.iloc[-1]["user_attrs_config_file"] == str(exp)
    run_mod.main(argv)  # what the container does after the run finished
    assert "nothing to do" in capsys.readouterr().out

    # --resume with a changed config is refused (before anything trains), unless --force
    with pytest.raises(SystemExit, match=r"ppo.n_epochs: 2 -> 5"):
        run_mod.main([*argv, "ppo.n_epochs=5"])
    run_mod.main([*argv[:-1], "run.n_updates=3", "--resume"])  # extending the run is allowed
    assert load_run_config(tmp_path / "final").run.n_updates == 3
    run_mod.main([*argv, "run.n_updates=4", "ppo.n_epochs=5", "--force"])
    out = capsys.readouterr().out
    assert "--force: resuming" in out and load_run_config(tmp_path / "final").ppo.n_epochs == 5


def test_print_config_shows_the_resolved_yaml(capsys):
    import agents.ppo.cli.run as run_mod

    run_mod.main(["--config", "configs/experiments/baseline-selfplay.yaml", "--print-config", "ppo.lr=1e-4"])
    out = capsys.readouterr().out
    assert "lr: 0.0001" in out and "benchmark: benchmarks/bench-v1.jsonl" in out and "n_updates: 5000" in out


# --- tune.py ---------------------------------------------------------------------------------

def test_tune_keeps_going_after_a_crashed_trial():
    from agents.ppo.cli.tune import run_trials

    study = optuna.create_study(direction="maximize")

    def objective(trial):
        if trial.number == 0:
            raise RuntimeError("boom")
        return 0.5

    run_trials(study, objective, 3)
    S = optuna.trial.TrialState
    assert [t.state for t in study.trials] == [S.FAIL, S.COMPLETE, S.COMPLETE]


def test_tune_keeps_going_when_optuna_itself_fails():
    from agents.ppo.cli.tune import run_trials

    study = optuna.create_study(direction="maximize")
    real_optimize, calls = study.optimize, []

    def optimize(*a, **kw):  # an error raised by Optuna's own tell, outside `catch`
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("Record does not exist.")
        return real_optimize(*a, **kw)

    study.optimize = optimize
    run_trials(study, lambda t: 0.5, 2)
    assert len(calls) == 2 and len(study.trials) == 1


def test_tune_config_and_overrides_reach_the_trials(tmp_path, monkeypatch):
    import agents.ppo.cli.tune as tune_mod

    class Result:
        best_objective, final_objective = 0.9, 0.5

    seen = []
    monkeypatch.setattr(tune_mod, "train", lambda cfg, name, **kw: seen.append(cfg) or Result())
    monkeypatch.setattr(tune_mod.signal, "signal", lambda *a: None)
    argv = ["--config", "configs/tune/ppo-core.yaml", "--storage", sqlite(tmp_path), "run.n_updates=7"]
    tune_mod.main([*argv, "--trials", "2", "run.n_envs=3", "eval.episodes=4"])
    assert len(seen) == 2 and all((c.run.n_updates, c.run.n_envs, c.eval.episodes) == (7, 3, 4) for c in seen)
    assert all(c.eval.every == 20 and c.eval.benchmark == "benchmarks/bench-v1.jsonl" for c in seen)  # from the file
    assert all(c.eval.objective == "battle_win_rate" and c.eval.benchmark_only for c in seen)
    study = optuna.load_study(study_name="ppo-tune", storage=sqlite(tmp_path))
    assert [t.value for t in study.trials] == [0.5, 0.5]  # final_objective, not the best eval
    searched = ["clip_eps", "entropy_coef", "gae_lambda", "lr", "n_epochs"]
    for t, c in zip(study.trials, seen):
        assert t.user_attrs["tuned_params"] == searched
        assert c.ppo.lr == t.params["lr"] and c.ppo.n_epochs == t.params["n_epochs"]
        assert 1e-5 <= c.ppo.lr <= 1e-3 and 2 <= c.ppo.n_epochs <= 8
    # rerunning the same command continues the study
    tune_mod.main([*argv, "--trials", "1", "eval.episodes=4"])
    assert len(optuna.load_study(study_name="ppo-tune", storage=sqlite(tmp_path)).trials) == 3
    # ... but not with values that mean something else
    for other in ("eval.objective=win_rate", "eval.episodes=5"):
        with pytest.raises(SystemExit, match="scored differently"):
            tune_mod.main([*argv, "--trials", "1", "eval.episodes=4", other])
    assert len(seen) == 3


def test_tune_refuses_a_study_from_before_the_scoring_rule(tmp_path):
    import agents.ppo.cli.tune as tune_mod

    storage = tune_study(tmp_path)  # trials, but no "scoring" attr
    with pytest.raises(SystemExit, match="not recorded"):
        tune_mod.main(["--storage", storage, "--trials", "1"])
    assert len(optuna.load_study(study_name="ppo-tune", storage=storage).trials) == 2


def test_trial_value_is_the_mean_of_the_last_evals(tmp_path, monkeypatch):
    import importlib

    from agents.ppo.cli.tune import make_objective

    train_mod = importlib.import_module("agents.ppo.train")  # the package re-exports `train`, the function
    scores = iter([0.2, 0.9, 0.3, 0.1, 0.2])  # a lucky second eval
    monkeypatch.setattr(train_mod, "run_evals", lambda *a, **kw: ({train_mod.LEGACY_OBJECTIVE: next(scores)}, {}))
    cfg = tiny_cfg(tmp_path, n_updates=5, eval_every=1, checkpoint_every=0)
    study = optuna.create_study(study_name="t", storage=sqlite(tmp_path), direction="maximize")
    space = {"ppo.lr": {"type": "float", "low": 1e-4, "high": 1e-3}}
    study.optimize(make_objective(cfg, sqlite(tmp_path), space), n_trials=1)
    (trial,) = study.trials
    assert trial.value == pytest.approx(0.2)
    assert list(trial.intermediate_values.values()) == [0.2, 0.9, 0.3, 0.1, 0.2]
    _, _, best = load_checkpoint(tmp_path / "t-000" / "checkpoints" / "best.pt", device="cpu")
    assert best["update"] == 1  # best.pt still follows the single best eval


def test_search_space_yaml(tmp_path):
    from agents.ppo.config import ConfigError
    from agents.ppo.cli.tune import load_search_space

    (tmp_path / "base.yaml").write_text("search:\n  ppo:\n    lr: {type: float, low: 1.0e-4, high: 1.0e-3}\n"
                                        "    n_epochs: {type: int, low: 2, high: 4}\n")
    (tmp_path / "t.yaml").write_text("defaults: [base.yaml]\nsearch:\n  ppo:\n"
                                     "    lr: {type: float, low: 1.0e-5, high: 1.0e-2, log: true}\n"
                                     "  selfplay:\n    opponents: {type: categorical, choices: [others, all]}\n")
    space = load_search_space(tmp_path / "t.yaml")
    assert set(space) == {"ppo.lr", "ppo.n_epochs", "selfplay.opponents"}
    assert space["ppo.lr"]["low"] == 1e-5 and space["ppo.lr"]["log"] is True  # the later file wins
    for bad, match in (("search:\n  ppo:\n    nope: {type: int, low: 1, high: 2}\n", "not a config field"),
                       ("search:\n  ppo:\n    lr: {type: float, low: 1.0}\n", "needs low and high"),
                       ("search:\n  ppo:\n    lr: {type: normal}\n", "type must be"),
                       ("run: {seed: 1}\n", "no `search:`")):
        (tmp_path / "bad.yaml").write_text(bad)
        with pytest.raises(ConfigError, match=match):
            load_search_space(tmp_path / "bad.yaml")


# --- validate.py -----------------------------------------------------------------------------

def test_validate_reruns_top_trials_with_seeds_and_resumes(tmp_path):
    from agents.ppo.evaluation.validate import validate

    storage = tune_study(tmp_path, values=(0.6, 0.8, 0.7))
    base = tiny_cfg(tmp_path, n_updates=2, eval_every=1, checkpoint_every=0)
    lines = []
    table = validate("ppo-tune", storage, 1, [1, 2], base, log_fn=lines.append)
    assert [r["source"] for r in table] == ["ppo-tune:1"]  # the best trial (0.8)
    assert table[0]["seeds_done"] == 2
    for s in (1, 2):
        cfg = load_run_config(tmp_path / f"val-ppo-tune-t001-s{s}").to_flat()
        assert cfg["seed"] == s and cfg["lr"] == pytest.approx(2e-4) and cfg["n_updates"] == 2
    assert any("--from-trial ppo-tune:1" in line for line in lines)
    assert set(load_runs(study_name="ppo-validate", runs_dir=str(tmp_path))["state"]) == {"COMPLETE"}
    lines.clear()
    validate("ppo-tune", storage, 1, [1, 2], base, log_fn=lines.append)
    assert sum(line.endswith(": done") for line in lines) == 2  # finished runs are skipped


def test_validate_main_takes_the_tune_config_updates_and_overrides(tmp_path, monkeypatch, capsys):
    import agents.ppo.evaluation.validate as val_mod

    storage = tune_study(tmp_path, values=(0.6, 0.8))
    seen = []
    real_plan = val_mod.plan
    monkeypatch.setattr(val_mod, "plan", lambda *a, **kw: seen.append(a[4]) or real_plan(*a, **kw))
    monkeypatch.setattr(val_mod.signal, "signal", lambda *a: None)
    val_mod.main(["--storage", storage, "--top", "1", "--seeds", "1", "--dry-run", "--updates", "30",
                  f"run.runs_dir={tmp_path.as_posix()}", "run.n_envs=3"])
    (base,) = seen
    assert (base.run.n_updates, base.run.n_envs, base.eval.every) == (30, 3, 20)  # eval.every: ppo-tune.yaml
    assert "val-ppo-tune-t001-s1" in capsys.readouterr().out

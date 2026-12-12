"""The DQN trainer (agents/dqn) end to end: exploration, config checks, a tiny run, resuming, and its
checkpoints in the PPO package's tools."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")

from agents.dqn import DuelingQNetwork, Learner, ReplayBuffer, check_config, epsilon_greedy, train  # noqa: E402
from agents.ppo import ExperimentConfig, evaluate, load_checkpoint, load_metrics, load_runs  # noqa: E402
from agents.ppo.config import DQNConfig, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def tiny_cfg(tmp_path, **kw):
    """32 env steps per update; learning starts halfway through the first one."""
    base = dict(
        arch="dueling", hidden=(16,), n_envs=2, async_envs=False, n_steps=16, n_updates=3, eval_every=2, eval_episodes=2,
        checkpoint_every=2, runs_dir=str(tmp_path), max_rounds=6, dqn_buffer_size=200, dqn_learning_starts=16,
        dqn_batch_size=8, dqn_train_every=4, dqn_target_update_every=3, dqn_n_step=3, dqn_epsilon_decay_steps=100,
    )
    return ExperimentConfig.from_flat({**base, **kw})


# --- exploration ----------------------------------------------------------------------
def test_exploration_takes_every_legal_action_and_no_illegal_one():
    torch.manual_seed(0)
    model = DuelingQNetwork(4, 6, hidden=(8,))
    mask = torch.tensor([[True, False, True, False, False, True]]).expand(3000, -1)
    action = epsilon_greedy(model, torch.rand(3000, 4), mask, epsilon=1.0)
    counts = torch.bincount(action, minlength=6)
    assert (counts[[1, 3, 4]] == 0).all()
    assert ((counts[[0, 2, 5]] - 1000).abs() < 120).all()  # uniform over the legal ones


def test_epsilon_is_the_share_of_random_actions():
    torch.manual_seed(0)
    model = DuelingQNetwork(4, 4, hidden=(8,))
    obs, mask = torch.rand(1, 4).expand(4000, -1), torch.ones(4000, 4, dtype=torch.bool)
    best = model.q_values(obs[:1], mask[:1]).argmax().item()
    assert (epsilon_greedy(model, obs, mask, 0.0) == best).all()
    other = (epsilon_greedy(model, obs, mask, 0.4) != best).float().mean().item()
    assert other == pytest.approx(0.4 * 3 / 4, abs=0.03)


# --- the learner's schedules ------------------------------------------------------------
def test_gradient_steps_and_target_updates_follow_the_schedule():
    torch.manual_seed(0)
    params = DQNConfig(n_step=1, learning_starts=8, train_every=3, batch_size=4, target_update_every=4, lr=1e-2)
    learner = Learner(DuelingQNetwork(2, 2, hidden=(8,)), params)
    start = {k: v.clone() for k, v in learner.target.state_dict().items()}
    replay = ReplayBuffer(100, 2, 2, 2, n_step=1)

    def same(a, b):
        return all(torch.equal(a[k], b[k]) for k in a)

    grad_steps = []
    for _ in range(10):  # 2 env steps each: learning from 8 transitions on, then one gradient step per 3
        replay.add(np.random.default_rng(0).random((2, 2)), np.ones((2, 2)), [0, 1], [1.0, 0.0], [0, 0], [1.0, 1.0])
        learner.played(2, replay, None)
        grad_steps.append(learner.grad_steps)
        if learner.grad_steps < 4:
            assert same(learner.target.state_dict(), start)
    assert grad_steps == [0, 0, 0, 0, 1, 2, 2, 3, 4, 4] and learner.env_steps == 20
    assert same(learner.target.state_dict(), learner.model.state_dict()) and not same(learner.target.state_dict(), start)


# --- config ---------------------------------------------------------------------------
def test_dqn_yaml_differs_from_the_ppo_baseline_only_in_the_network():
    from agents.ppo.experiments import config_diff

    experiments = ROOT / "configs" / "experiments"
    base, cfg = load_config(experiments / "baseline-selfplay.yaml"), load_config(experiments / "dqn.yaml")
    check_config(cfg)
    assert config_diff(base, cfg) == {"run.arch": ("mlp", "dueling")}


@pytest.mark.parametrize("change, message", [
    ({"arch": "mlp"}, "run.arch"),
    ({"lr": 1e-3, "clip_eps": 0.3}, "ppo.lr, ppo.clip_eps"),
    ({"pbt_enabled": True}, "pbt.enabled"),
    ({"n_policies": 2}, "n_policies"),
    ({"sampling": "pfsp"}, "sampling"),
    ({"log_rollouts_every": 5}, "log_rollouts_every"),
    ({"opponent": "nobody"}, "opponent"),
    ({"dqn_learning_starts": 201}, "learning_starts"),  # more than the buffer holds: it would never learn
    ({"dqn_learning_starts": 7}, "learning_starts"),    # less than one 3-step window in each env
])
def test_settings_that_cannot_work_are_refused_before_anything_is_written(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        train(tiny_cfg(tmp_path, **change), "bad", log_fn=None)
    assert not list(tmp_path.iterdir())


# --- a tiny run -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("dqn")
    with pytest.warns(UserWarning, match="no benchmark"):
        return tiny_cfg(tmp_path), train(tiny_cfg(tmp_path), "smoke", log_fn=None)


def test_train_writes_a_run_like_ppos(run):
    cfg, result = run
    for f in ("checkpoints/latest.pt", "checkpoints/best.pt", "checkpoints/update_0001.pt", "config.yaml",
              "ghosts/latest.jsonl", "replays/update_0001.jsonl", "replays/vs_ghosts/update_0002.jsonl"):
        assert (result.run_dir / f).exists(), f
    m = load_metrics(result.run_dir)
    assert len(m) == 3
    assert m["dqn/env_steps"].tolist() == [32, 64, 96] and m["dqn/replay_size"].tolist() == [32, 64, 96]
    assert m["dqn/grad_steps"].tolist() == [4, 12, 20]  # from 16 transitions on, one per 4 env steps
    assert m["dqn/epsilon"].is_monotonic_decreasing
    assert {"dqn/loss", "dqn/td_error", "dqn/q", "dqn/target", "diag/grad_norm", "perf/sps", "ghosts/pool_size",
            "eval/battle_win_rate", "eval/vs_ghosts/win_rate", "diag/dormant_frac"} <= set(m.columns)
    assert not [c for c in m.columns if c.startswith("loss/")]
    runs = load_runs(study_name="dqn", runs_dir=cfg.run.runs_dir)
    assert runs["user_attrs_algo"].tolist() == ["dqn"] and runs["value"][0] == result.best_objective


def test_the_replay_holds_the_games_that_were_played(tmp_path, monkeypatch):
    """What train() stores: legal actions, the discount on round ends only, and max_rounds ending a game."""
    import importlib

    module = importlib.import_module("agents.dqn.train")
    made = []
    monkeypatch.setattr(module, "ReplayBuffer", lambda *a, **kw: made.append(ReplayBuffer(*a, **kw)) or made[-1])
    train(tiny_cfg(tmp_path, n_updates=1, n_steps=90, eval_every=0, checkpoint_every=0, max_rounds=2,
                   gamma=0.9, gamma_mode="round"),
          "r", log_fn=None)
    (buf,) = made
    n = buf.size
    assert n == 90 and buf.dones[:n].any()  # two rounds cost nobody every life: these are truncations
    assert buf.masks[:n][np.arange(n)[:, None], np.arange(2), buf.actions[:n]].all()
    assert set(np.unique(buf.gammas[:n])) == set(np.float32([0.9, 1.0]))
    assert (buf.gammas[:n][buf.dones[:n]] < 1).all()             # a game ends with a round
    assert (buf.rewards[:n][buf.gammas[:n] == 1.0] == 0).all()   # battles are fought at round ends


def test_resume_restores_everything_but_the_replay_buffer(tmp_path):
    cfg = tiny_cfg(tmp_path, n_updates=2, dqn_target_update_every=5)
    first = train(cfg, "r", log_fn=None)
    latest = torch.load(first.run_dir / "checkpoints" / "latest.pt", weights_only=False)
    assert latest["update"] == 1 and latest["dqn"]["env_steps"] == 64 and latest["dqn"]["grad_steps"] == 12
    online, target = latest["model"], latest["dqn"]["target"]
    assert any(not torch.equal(online[k], target[k]) for k in online)  # 2 steps past the last copy

    log = []
    # no learning this time, to see what was loaded: one more update leaves the networks alone
    train(cfg.with_flat(n_updates=3, dqn_learning_starts=150), "r", log_fn=log.append, resume=True)
    again = torch.load(first.run_dir / "checkpoints" / "latest.pt", weights_only=False)
    assert all(torch.equal(again["model"][k], online[k]) and torch.equal(again["dqn"]["target"][k], target[k])
               for k in online)
    assert str(again["optimizer"]) == str(latest["optimizer"])
    assert again["update"] == 2 and again["dqn"]["env_steps"] == 96 and again["dqn"]["grad_steps"] == 12
    assert any("restored" in line and "ghosts" in line for line in log) and any("refilling" in line for line in log)
    m = load_metrics(first.run_dir)
    assert m.index.tolist() == [0, 1, 2] and m["dqn/replay_size"].tolist() == [32, 64, 32]
    assert m["dqn/epsilon"][2] == pytest.approx(cfg.dqn.epsilon_at(96)) and np.isnan(m["dqn/loss"][2])


def test_cli_trains_resumes_and_then_has_nothing_to_do(tmp_path, monkeypatch, capsys):
    import agents.dqn.run as cli
    import agents.ppo.cli.run as ppo_cli

    monkeypatch.setattr(ppo_cli.signal, "signal", lambda *a: None)  # leave pytest's SIGTERM alone
    args = ["--config", str(ROOT / "configs/experiments/dqn.yaml"), "--name", "cli", "--resume", f"run.runs_dir={tmp_path}",
            "run.n_envs=2", "run.async_envs=false", "run.hidden=[16]", "ppo.n_steps=16", "eval.every=0",
            "dqn.learning_starts=16", "dqn.batch_size=8", "dqn.buffer_size=200"]
    cli.main([*args, "run.n_updates=1"])
    cli.main([*args, "run.n_updates=2"])
    assert "resuming from update 1" in capsys.readouterr().out
    cli.main([*args, "run.n_updates=2"])
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="dqn.batch_size"):
        cli.main([*args, "run.n_updates=2", "dqn.batch_size=4"])


# --- its checkpoints in the other tools ---------------------------------------------------
def test_evaluate_the_league_and_a_warm_start_take_a_dqn_checkpoint(run, tmp_path):
    from agents.ppo.evaluation.league import League

    cfg, result = run
    best = result.run_dir / "checkpoints" / "best.pt"
    model, got, _ = load_checkpoint(best, device="cpu")
    assert isinstance(model, DuelingQNetwork) and got == cfg
    (rec,) = evaluate(model, 1, env_kwargs={"max_rounds": 4}, record_frames=False)
    assert rec.steps and not any(s.invalid for s in rec.steps)

    league = League(tmp_path / "league", anchors={"bot:buy_one": 500.0})
    league.add(str(best), "dqn")
    assert league.play(games=1, log=lambda *_: None) == 2  # one game in each direction

    warm = train(cfg.with_flat(n_updates=1, n_steps=4, init_from=str(best), eval_every=0, checkpoint_every=0), "warm",
                 log_fn=None)
    trained = torch.load(best, weights_only=False)["model"]
    assert all(torch.equal(v, trained[k]) for k, v in warm.model.state_dict().items())  # 8 steps: no learning yet

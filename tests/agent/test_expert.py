"""Expert iteration (agents/ppo/analysis/expert.py): the stop rule, weights in the env workers, the loop, its
checkpoints and resuming."""

import json
from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")

from agents.ppo import ActorCritic, ExperimentConfig, evaluate, load_checkpoint, load_replays, make_vec_env  # noqa: E402
from agents.ppo.analysis import expert as expert_module  # noqa: E402
from agents.ppo.analysis.expert import (  # noqa: E402
    ExpertEnv, ExpertParams, compare, evaluate_guided, expert_iteration, gap_closed, network_weights,
)
from agents.ppo.analysis.guided_search import GuidedSearchBot  # noqa: E402
from sap.env.actions import ACTIONS  # noqa: E402
from sap.env.observation import OBS_SIZE  # noqa: E402

SEARCH = dict(beam=2, depth=3, k_ghosts=2)


def tiny_cfg(tmp_path, **kw):
    return ExperimentConfig.from_flat({**dict(
        n_envs=2, n_steps=12, n_updates=2, n_epochs=2, minibatch_size=8, hidden=(16,), async_envs=False, eval_every=1,
        eval_episodes=2, checkpoint_every=0, runs_dir=str(tmp_path), max_rounds=3), **kw})


TINY = ExpertParams(beta=1.0, search_episodes=2, tolerance=-9.0)  # never stops early


def net(seed: int) -> ActorCritic:
    torch.manual_seed(seed)
    return ActorCritic(OBS_SIZE, len(ACTIONS), hidden=(16,))


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


# --- the stop rule ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(("gaps", "closed"), [
    ([], False),
    ([0.01, 0.01], False),                  # not for long enough
    ([0.01, 0.01, 0.01], True),
    ([0.3, 0.2, 0.01, 0.0, -0.1], True),    # the policy overtaking its search counts
    ([0.01, 0.01, 0.01, 0.2], False),       # only the latest ones matter
    ([0.01, 0.2, 0.01, 0.01], False),       # in a row
    ([0.02, 0.02, 0.02], False),            # below, not at
    ([float("nan")] * 3, False),
])
def test_the_loop_stops_after_a_small_gap_for_patience_iterations(gaps, closed):
    assert gap_closed(gaps, tolerance=0.02, patience=3) is closed


@pytest.mark.parametrize("bad", [{"beta": 0.0}, {"patience": 0}, {"value_warmup": 30_000}, {"search_episodes": 3}, {"search_episodes": 0}])
def test_bad_settings_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        expert_iteration(tiny_cfg(tmp_path), "bad", ExpertParams(**{"search_episodes": 2, **bad}), log_fn=None)
    assert not (tmp_path / "bad").exists()


# --- the workers --------------------------------------------------------------------------------------------
def labelled_envs(model, async_envs: bool):
    options = {**SEARCH, "prior_weight": 20.0}  # a strong prior: the plans follow the network
    envs, obs, mask = make_vec_env(2, async_envs=async_envs, seed=0, max_rounds=3, wrappers=[
        partial(ExpertEnv, model=model, options=options, one_thread=async_envs)])
    envs.set_attr("rank", [0, 1])
    return envs, options


def test_new_weights_reach_the_worker_processes():
    old, new = net(0), net(1)
    envs, options = labelled_envs(old, async_envs=True)
    try:
        before = envs.get_attr("bot_action")
        after = envs.call("set_network", network_weights(new), 0.2)
        assert envs.get_attr("bot_action") == after
        # the labels are what a search with the new network picks, here in this process
        for model, labels in ((old, before), (new, after)):
            local, _ = labelled_envs(model, async_envs=False)
            assert local.get_attr("bot_action") == labels
        assert before != after
        # and so are the evaluation games, whatever worker plays them
        games = evaluate_guided(envs, 3, 5, {"max_rounds": 3})
        expected = evaluate(GuidedSearchBot(new, **options), 3, seed=5, env_kwargs={"max_rounds": 3}, record_frames=False)
        assert [g.seed for g in games] == [10_005, 10_006, 10_007]
        assert [[s.action for s in g.steps] for g in games] == [[s.action for s in g.steps] for g in expected]
        assert envs.get_attr("bot_action") == after  # the games being labelled went untouched
    finally:
        envs.close()


def test_new_weights_replace_a_plan_made_with_the_old_ones():
    envs, _ = labelled_envs(net(0), async_envs=False)
    env = envs.envs[0]
    plan = env.bot._plan
    label = envs.call("set_network", network_weights(net(1)), 0.2)[0]
    assert env.bot._plan is not plan and env.bot._step == 1
    assert label == env.bot._plan.actions[0] == env.bot_action


# --- the loop ------------------------------------------------------------------------------------------------
def test_the_gap_is_search_minus_policy_in_battles():
    class Game:
        steps, rounds, ret = [], 4, 0.0

        def __init__(self, won, wins, losses):
            self.won, self.wins, self.losses, self.draws = won, wins, losses, 0

    m = compare([Game(True, 2, 2), Game(False, 1, 3)], [Game(True, 4, 0), Game(True, 3, 1)])
    assert (m["exit/policy_win_rate"], m["exit/search_win_rate"], m["exit/game_gap"]) == (0.5, 1.0, 0.5)
    assert m["exit/policy_battle_win_rate"] == 3 / 8 and m["exit/search_battle_win_rate"] == 7 / 8
    assert m["exit/gap"] == 0.5


def test_a_tiny_run_from_scratch_then_resumed_then_as_a_warm_start(tmp_path):
    cfg = tiny_cfg(tmp_path, n_steps=40, checkpoint_every=1)
    res = expert_iteration(cfg, "exit", TINY, search=SEARCH, log_fn=None)
    m = rows(res.run_dir)
    assert [r["update"] for r in m] == [0, 1]
    for key in ("distill/ce", "distill/agree", "eval/battle_win_rate", "exit/policy_battle_win_rate",
                "exit/search_battle_win_rate", "exit/gap", "perf/sps"):
        assert all(key in r for r in m), key
    assert m[-1]["distill/value_samples"] > 0 and "distill/value_mse" in m[-1]  # 3-round games have ended
    files = {p.name for p in (res.run_dir / "checkpoints").iterdir()}
    assert files == {"latest.pt", "best.pt", "update_0000.pt", "update_0001.pt"}
    raw, searched = (load_replays(res.run_dir / "replays" / f / "update_0001.jsonl") for f in (".", "search"))
    assert [r.seed for r in raw] == [r.seed for r in searched]

    model, _, ckpt = load_checkpoint(res.run_dir / "checkpoints" / "latest.pt")
    assert len(evaluate(model, 1, env_kwargs={"max_rounds": 2})) == 1
    assert ckpt["update"] == 1 and ckpt["expert"]["gaps"] == [r["exit/gap"] for r in m]

    cfg = tiny_cfg(tmp_path, n_steps=40, checkpoint_every=1, n_updates=3)
    again = expert_iteration(cfg, "exit", TINY, search=SEARCH, resume=True, log_fn=None)
    assert [r["update"] for r in rows(again.run_dir)] == [0, 1, 2]
    _, _, ckpt = load_checkpoint(again.run_dir / "checkpoints" / "latest.pt")
    assert len(ckpt["expert"]["gaps"]) == 3 and again.best_objective >= res.best_objective

    logs = []
    start = res.run_dir / "checkpoints" / "latest.pt"
    warm = tiny_cfg(tmp_path, n_updates=1, init_from=str(start), lr=1e-12)
    out = expert_iteration(warm, "warm", TINY, search=SEARCH, log_fn=logs.append)
    expected = load_checkpoint(start)[0].state_dict()
    assert all(torch.allclose(a, expected[k], atol=1e-6) for k, a in out.model.state_dict().items())
    assert str(start) in logs[-2]


def test_the_value_head_guides_the_search_only_after_its_warmup(tmp_path):
    params = ExpertParams(beta=1.0, search_episodes=2, tolerance=-9.0, value_weight=0.3, value_warmup=60)
    res = expert_iteration(tiny_cfg(tmp_path, n_steps=30, n_updates=4), "warmup", params, search=SEARCH, log_fn=None)
    m = rows(res.run_dir)
    assert [r["exit/value_weight"] for r in m] == [0.3 if r["distill/value_samples"] >= 60 else 0.0 for r in m]
    assert m[0]["exit/value_weight"] == 0.0 and m[-1]["exit/value_weight"] == 0.3
    # a resumed run starts with an empty value buffer but doesn't warm up again
    expert_iteration(tiny_cfg(tmp_path, n_steps=2, n_updates=5), "warmup", params, search=SEARCH, resume=True, log_fn=None)
    assert rows(res.run_dir)[-1]["exit/value_weight"] == 0.3 and rows(res.run_dir)[-1]["distill/value_samples"] < 60

    envs, _ = labelled_envs(net(0), async_envs=False)
    envs.call("set_network", network_weights(net(0)), 0.0)
    assert all(env.bot.value_weight == env.search_options["value_weight"] == 0.0 for env in envs.envs)


def test_the_run_stops_by_itself_once_the_gap_is_closed(tmp_path):
    cfg = tiny_cfg(tmp_path, n_updates=9, n_steps=4)
    logs = []
    res = expert_iteration(cfg, "stops", ExpertParams(search_episodes=1, tolerance=5.0, patience=2), search=SEARCH,
                           log_fn=logs.append)
    assert len(rows(res.run_dir)) == 2 and "stopping" in logs[-1]


def test_the_teacher_plays_with_the_network_of_the_last_iteration(tmp_path, monkeypatch):
    sent = []
    real = expert_module.network_weights
    monkeypatch.setattr(expert_module, "network_weights", lambda m: sent.append({k: v.copy() for k, v in real(m).items()}) or sent[-1])
    res = expert_iteration(tiny_cfg(tmp_path, n_steps=4), "sent", TINY, search=SEARCH, log_fn=None)
    assert len(sent) == 2
    assert all(np.array_equal(sent[-1][k], v.numpy()) for k, v in res.model.state_dict().items())


# --- CLI ------------------------------------------------------------------------------------------------------
def test_cli_passes_its_settings_and_checks_a_resume(tmp_path, monkeypatch, capsys):
    calls = []
    real = expert_module.expert_iteration

    def fast(cfg, name, params, **kw):  # the CLI's own settings, with in-process envs
        calls.append((cfg, params, kw))
        cfg.run.async_envs = False
        return real(cfg, name, params, log_fn=None, **kw)

    monkeypatch.setattr(expert_module, "expert_iteration", fast)
    argv = ["--name", "cli", "--runs-dir", str(tmp_path), "--hidden", "16", "--n-envs", "1", "--n-steps", "2", "--beam", "1",
            "--depth", "1", "--k-ghosts", "1", "--eval-episodes", "1", "--search-episodes", "1", "--prior-weight", "2"]
    expert_module.main([*argv, "--iters", "1", "--tolerance", "-9"])
    cfg, params, kw = calls[0]
    assert cfg.run.hidden == (16,) and params.prior_weight == 2 and kw["search"] == {"beam": 1, "depth": 1, "k_ghosts": 1}

    # the run above saved async_envs=False; a real one saves what the CLI builds
    monkeypatch.setattr(expert_module, "check_resume_config", lambda *a: {})
    expert_module.main([*argv, "--iters", "1", "--resume"])
    assert "already reached 1 iterations; nothing to do" in capsys.readouterr().out and len(calls) == 1
    expert_module.main([*argv, "--iters", "2", "--resume", "--tolerance", "9", "--patience", "1"])
    assert "already stopped" in capsys.readouterr().out and len(calls) == 1
    with pytest.raises(SystemExit, match="prior_weight: 2.0 -> 3.0"):
        expert_module.main([*argv, "--iters", "2", "--resume", "--prior-weight", "3"])

    init = tmp_path / "cli" / "checkpoints" / "latest.pt"
    monkeypatch.setattr(expert_module, "expert_iteration", lambda cfg, *a, **k: calls.append(cfg) or (_ for _ in ()).throw(SystemExit))
    with pytest.raises(SystemExit):
        expert_module.main(["--name", "warm", "--init-from", str(init)])
    assert calls[-1].run.hidden == (16,) and calls[-1].run.init_from == str(init)  # the checkpoint's network

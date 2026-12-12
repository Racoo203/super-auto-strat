"""Behaviour cloning from scripted bots: labels from the env wrapper, value targets, distillation with a
bot teacher, and PPO's decaying KL penalty to the warm start."""

import json
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")

from agents.baselines import BotLabels, BuyOneBot, GreedyBot, StackerBot, make_bot  # noqa: E402
from agents.baselines.base import END_TURN, REROLL  # noqa: E402
from agents.baselines.registry import BOTS  # noqa: E402
from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, PPOParams, RolloutBuffer, load_checkpoint, make_vec_env, ppo_update, train,
)
from agents.ppo.analysis import distill as distill_module  # noqa: E402
from agents.ppo.analysis.cloning import BotGames, ValueBuffer, cloning_loss, fit, game_returns  # noqa: E402
from agents.ppo.config import load_config  # noqa: E402
from agents.ppo.experiments import check_resume_config, config_diff  # noqa: E402
from sap.env import SapEnv  # noqa: E402
from sap.env.observation import encode_observation  # noqa: E402
from sap.ghosts import Ghost, GhostOpponent, GhostPool  # noqa: E402
from sap.pets import make_pet  # noqa: E402
from sap.team import Team  # noqa: E402

distill, distill_loss = distill_module.distill, distill_module.distill_loss
ROOT = Path(__file__).resolve().parents[2]


def tiny_cfg(tmp_path, **kw):
    base = dict(
        n_envs=2, n_steps=16, n_updates=2, minibatch_size=16, hidden=(16,), async_envs=False,
        eval_every=0, eval_episodes=0, checkpoint_every=0, runs_dir=str(tmp_path),
    )
    return ExperimentConfig.from_flat({**base, **kw})


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def random_legal(mask, rng):
    return np.array([rng.choice(np.flatnonzero(m)) for m in mask])


# --- labels ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("max_rounds", [2, 40])  # 2: every game is cut off; 40: every game is lost
def test_labels_are_legal_and_what_a_fresh_bot_picks_across_game_ends(max_rounds):
    envs, obs, mask = make_vec_env(3, async_envs=False, seed=0, wrappers=[partial(BotLabels, bot="greedy")],
                                   max_rounds=max_rounds)
    labels, rng, ends = np.asarray(envs.get_attr("bot_action")), np.random.default_rng(0), {True: 0, False: 0}
    for _ in range(150):
        for i, env in enumerate(envs.envs):
            base = env.unwrapped
            assert mask[i][labels[i]]
            assert labels[i] == GreedyBot().act(base, obs[i], base.action_masks())
            assert np.array_equal(mask[i], base.action_masks())
            now = encode_observation(base.game, base.shop_actions, base.max_shop_actions, base.max_rounds)
            assert np.array_equal(obs[i], now)
        student = np.where(rng.random(3) < 0.5, END_TURN, random_legal(mask, rng))  # anything but the bot
        obs, _, terminated, truncated, info = envs.step(student)
        mask, labels = info["action_mask"], info["bot_action"]
        done = terminated | truncated
        ends[True] += truncated.sum()
        ends[False] += terminated.sum()
        if done.any():
            assert "bot_action" not in info["final_info"]  # nothing to decide in a finished game
    assert ends[max_rounds == 2] >= 6 and ends[max_rounds != 2] == 0


def test_the_bot_is_reset_once_per_game(monkeypatch):
    class Counting(GreedyBot):
        resets = 0

        def reset(self):
            Counting.resets += 1

    monkeypatch.setitem(BOTS, "counting", Counting)
    envs, _, mask = make_vec_env(1, async_envs=False, seed=0, wrappers=[partial(BotLabels, bot="counting")], max_rounds=1)
    assert Counting.resets == 1
    ends = 0
    while ends < 3:
        _, _, terminated, truncated, _ = envs.step(np.array([END_TURN]))
        ends += int((terminated | truncated)[0])
    assert Counting.resets == 4


def test_labels_work_in_worker_processes_and_attributes_reach_the_game():
    envs, obs, mask = make_vec_env(2, seed=0, wrappers=[partial(BotLabels, bot="greedy")])
    try:
        pool = GhostPool()
        pool.add([Ghost(Team("g", [make_pet("Ant")]), 1, source=7)], random.Random(0), frozen=True)
        envs.set_attr("opponent_fn", [GhostOpponent(pool, frozen_prob=1.0) for _ in range(2)])
        labels = np.asarray(envs.get_attr("bot_action"))
        sync, s_obs, _ = make_vec_env(2, async_envs=False, seed=0, wrappers=[partial(BotLabels, bot="greedy")])
        for _ in range(5):  # no battle yet: the same games in both
            assert np.array_equal(labels, sync.get_attr("bot_action")) and np.array_equal(obs, s_obs)
            if (labels == END_TURN).any():
                break
            (obs, *_, info), (s_obs, *_) = envs.step(labels), sync.step(labels)
            labels = info["bot_action"]
        *_, info = envs.step(np.full(2, END_TURN))
        assert info["opponent_source"].tolist() == [7, 7]
        assert [len(s) for s in envs.call("pop_snapshots")] == [1, 1]
    finally:
        envs.close()


def test_a_wrapped_env_plays_the_same_game_and_the_default_has_no_labels():
    plain, obs, mask = make_vec_env(1, async_envs=False, seed=3)
    labelled, l_obs, _ = make_vec_env(1, async_envs=False, seed=3, wrappers=[partial(BotLabels, bot="greedy")])
    rng = np.random.default_rng(1)
    for _ in range(60):
        assert np.array_equal(obs, l_obs)
        action = random_legal(mask, rng)
        obs, r, *_, info = plain.step(action)
        l_obs, l_r, *_, l_info = labelled.step(action)
        mask = info["action_mask"]
        assert np.array_equal(r, l_r) and "bot_action" not in info and "bot_action" in l_info


def test_bots_that_count_their_actions_forget_the_ones_nobody_played():
    env = BotLabels(SapEnv(), "buy_one")
    _, info = env.reset(seed=0)
    buy = info["bot_action"]
    assert isinstance(env.bot, BuyOneBot) and buy != END_TURN
    other = next(a for a in np.flatnonzero(info["action_mask"]) if env.unwrapped.actions[a][0] == "freeze_pet")
    assert env.step(other)[-1]["bot_action"] == buy        # overruled: it still wants to buy
    assert env.step(buy)[-1]["bot_action"] == END_TURN     # played: one buy a turn
    other = next(a for a in np.flatnonzero(env.unwrapped.action_masks()) if a != END_TURN)
    assert env.step(other)[-1]["bot_action"] == END_TURN   # overruling that does not undo the buy

    stacker = StackerBot()
    stacker._rerolls, stacker._rerolled = 3, True  # it just asked for its third reroll
    stacker.overruled()
    stacker.overruled()  # nothing more to take back
    assert stacker._rerolls == 2 and REROLL != END_TURN


# --- value targets ------------------------------------------------------------------------------------
def test_game_returns_discount_only_at_round_ends():
    # shop, battle won, shop, battle lost = the end; gamma 0.5 between rounds
    assert game_returns([0, 1, 0, -1], [1, 0.5, 1, 0.5]).tolist() == [0.5, 0.5, -1.0, -1.0]


class FakeEnvs:
    """Two envs, scripted: every game lasts 4 steps with rewards 0, +1, 0, -1 (env 1: ten times that) and
    rounds that end on steps 2 and 4. The observation is (env, global step)."""

    def __init__(self):
        self.t = 0
        self.actions = []

    def obs(self):
        return np.array([[0.0, self.t], [1.0, self.t]], dtype=np.float32)

    def get_attr(self, name):
        assert name == "bot_action"
        return (1, 1)

    def step(self, action):
        self.actions.append(np.asarray(action).tolist())
        reward = np.array([0, 1, 0, -1])[self.t % 4] * np.array([1.0, 10.0])
        done = np.full(2, self.t % 4 == 3)
        ended = {"round_end": np.full(2, self.t % 2 == 1), "_round_end": np.full(2, self.t % 2 == 1)}
        info = {"action_mask": np.ones((2, 3), bool), "bot_action": np.array([1, 1])}
        info.update({"final_info": ended} if done[0] else ended)
        self.t += 1
        return self.obs(), reward, done, np.zeros(2, bool), info


class Draws:
    """A generator whose random() gives chosen numbers (sampling from the buffer isn't used here)."""

    def __init__(self, *numbers):
        self.numbers = list(numbers)

    def random(self, n=None):
        return self.numbers.pop(0) if n is None else np.array([self.numbers.pop(0) for _ in range(n)])


class AlwaysTwo:
    def act(self, obs, mask):
        return torch.full((len(obs),), 2), None, None


def test_value_targets_come_only_from_the_teachers_finished_games():
    # game 1: env 0 teacher, env 1 student. game 2: env 0 student, env 1 teacher
    rng = Draws(0.1, 0.9, 0.9, 0.1, 0.9, 0.9)
    envs = FakeEnvs()
    values = ValueBuffer(100, 2, rng)
    games = BotGames(envs, envs.obs(), np.ones((2, 3), bool), values, rng, gamma=0.5, gamma_mode="round")
    obs, mask, labels, share = games.collect(AlwaysTwo(), 3, 0.5, "cpu")
    assert obs.shape == (6, 2) and mask.shape == (6, 3) and labels.tolist() == [1] * 6 and share == 0.5
    assert len(values) == 0  # the game is still running: its samples wait for the next iteration
    games.collect(AlwaysTwo(), 3, 0.5, "cpu")
    assert envs.actions == [[1, 2]] * 4 + [[2, 1]] * 2  # the same player for the whole game
    assert values.obs[:4].tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]
    assert values.returns[:4].tolist() == [0.5, 0.5, -1.0, -1.0]
    games.collect(AlwaysTwo(), 3, 0.5, "cpu")
    assert len(values) == 8  # env 0's second game was the student's
    assert values.obs[4:8].tolist() == [[1, 4], [1, 5], [1, 6], [1, 7]]
    assert values.returns[4:8].tolist() == [5.0, 5.0, -10.0, -10.0]


def test_gamma_mode_step_discounts_every_step():
    rng = Draws(0.1, 0.1, 0.1, 0.1)
    envs = FakeEnvs()
    values = ValueBuffer(100, 2, rng)
    games = BotGames(envs, envs.obs(), np.ones((2, 3), bool), values, rng, gamma=0.5, gamma_mode="step")
    _, _, _, share = games.collect(None, 4, 1.0, "cpu")  # the student is never asked
    assert share == 1.0
    assert values.returns[:4].tolist() == [0.375, 0.75, -0.5, -1.0]


def test_value_buffer_is_bounded_and_empty_until_filled():
    buf = ValueBuffer(3, 1, np.random.default_rng(0))
    assert buf.sample(4) is None
    buf.add(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
    buf.add(np.array([[3.0], [4.0]]), np.array([3.0, 4.0]))
    assert len(buf) == 3 and sorted(buf.returns.tolist()) == [2.0, 3.0, 4.0]
    obs, returns = buf.sample(50)
    assert torch.equal(obs[:, 0], returns) and set(returns.tolist()) == {2.0, 3.0, 4.0}
    buf.add(np.arange(5.0).reshape(5, 1), np.arange(5.0))  # more than it holds: the newest stay
    assert len(buf) == 3 and sorted(buf.returns.tolist()) == [2.0, 3.0, 4.0]
    with pytest.raises(ValueError):
        ValueBuffer(0, 1, np.random.default_rng(0))


# --- the student ----------------------------------------------------------------------------------------
def test_a_tiny_student_agrees_with_greedy_on_a_fixed_state_set():
    env, bot = SapEnv(), make_bot("greedy")
    states, masks, labels = [], [], []
    for seed in range(8):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            states.append(obs)
            masks.append(info["action_mask"])
            labels.append(bot.act(env, obs, info["action_mask"]))
            obs, _, terminated, truncated, info = env.step(labels[-1])
            done = terminated or truncated
    obs, mask, label = torch.tensor(np.array(states)), torch.tensor(np.array(masks)), torch.tensor(labels)
    assert len(label) > 300

    torch.manual_seed(0)
    student = ActorCritic(obs.shape[1], mask.shape[1], hidden=(64,))
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    for _ in range(150):
        loss, stats = cloning_loss(student, obs, mask, label, None)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert "distill/value_mse" not in stats
    with torch.no_grad():
        dist, _ = student.distribution(obs, mask)
    assert (dist.logits.argmax(-1) == label).float().mean() > 0.95


def test_cloning_loss_is_cross_entropy_plus_weighted_value_mse():
    torch.manual_seed(0)
    student = ActorCritic(4, 3, hidden=(8,))
    obs, mask, labels = torch.rand(5, 4), torch.ones(5, 3, dtype=torch.bool), torch.tensor([0, 1, 2, 1, 0])
    v_obs, returns = torch.rand(7, 4), torch.rand(7)
    loss, stats = cloning_loss(student, obs, mask, labels, (v_obs, returns), value_coef=0.3)
    logits, _ = student(obs)
    ce = torch.nn.functional.cross_entropy(logits, labels)
    mse = torch.nn.functional.mse_loss(student(v_obs)[1], returns)
    assert loss.item() == pytest.approx((ce + 0.3 * mse).item())
    assert stats["distill/ce"] == pytest.approx(ce.item()) and stats["distill/value_mse"] == pytest.approx(mse.item())


def test_fit_is_epochs_of_clipped_minibatch_steps():
    """The loop distill had before expert iteration shared it, step by step."""
    obs, mask, labels = torch.rand(10, 4), torch.ones(10, 3, dtype=torch.bool), torch.arange(10) % 3
    ppo = PPOParams(n_epochs=2, minibatch_size=4, max_grad_norm=0.1)

    def new():
        torch.manual_seed(0)
        model = ActorCritic(4, 3, hidden=(8,))
        return model, torch.optim.Adam(model.parameters(), lr=0.01)

    model, opt = new()
    torch.manual_seed(1)
    stats = fit(model, opt, 10, lambda mb: cloning_loss(model, obs[mb], mask[mb], labels[mb], None), ppo)

    expected, opt = new()
    torch.manual_seed(1)
    ces = []
    for _ in range(2):
        perm = torch.randperm(10)
        for mb in (perm[:4], perm[4:8], perm[8:]):
            loss, st = cloning_loss(expected, obs[mb], mask[mb], labels[mb], None)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expected.parameters(), 0.1)
            opt.step()
            ces.append(st["distill/ce"])
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), expected.state_dict().values()))
    assert stats["distill/ce"] == float(np.mean(ces))


def test_distill_from_a_bot_logs_its_metrics_and_learns(tmp_path):
    cfg = tiny_cfg(tmp_path, hidden=(32,), lr=3e-3, n_steps=64, n_epochs=4, eval_every=4, eval_episodes=2, max_rounds=4)
    res = distill("bot:greedy", cfg, "bc", iters=8, log_fn=None)
    m = rows(res.run_dir)
    assert m[-1]["distill/ce"] < m[0]["distill/ce"] and m[-1]["distill/agree"] > m[0]["distill/agree"]
    assert m[0]["distill/beta"] == m[0]["distill/teacher_share"] == 1.0 and m[-1]["distill/beta"] == 0.0
    assert m[-1]["distill/value_samples"] > 0 and "distill/value_mse" in m[-1]  # the buffer outlives beta
    assert "eval/teacher_battle_win_rate" in m[0] and "eval/battle_win_rate" in m[-1]
    assert (res.run_dir / "checkpoints" / "best.pt").exists()
    _, _, ckpt = load_checkpoint(res.run_dir / "checkpoints" / "latest.pt")
    assert ckpt["teacher"] == "bot:greedy"


def test_distill_from_the_search_bot_without_a_finished_game(tmp_path):
    cfg = tiny_cfg(tmp_path, n_steps=4)
    res = distill("bot:search", cfg, "search", iters=2, bot_options={"beam": 1, "depth": 2, "k_ghosts": 1}, log_fn=None)
    m = rows(res.run_dir)
    assert len(m) == 2 and m[-1]["distill/value_samples"] == 0 and "distill/value_mse" not in m[-1]


def test_bot_teachers_refuse_logged_rollouts_and_checkpoints_refuse_bot_options(tmp_path):
    with pytest.raises(ValueError, match="checkpoint teacher"):
        distill("bot:greedy", tiny_cfg(tmp_path), from_rollouts="runs/x")
    with pytest.raises(ValueError, match="bot teacher"):
        distill("runs/x/best.pt", tiny_cfg(tmp_path), bot_options={"beam": 2})
    with pytest.raises(ValueError, match="unknown bot"):
        distill("bot:nope", tiny_cfg(tmp_path))


def test_a_checkpoint_teachers_loss_is_kl_plus_value_mse():
    torch.manual_seed(0)
    student, teacher = ActorCritic(4, 3, hidden=(8,)), ActorCritic(4, 3, hidden=(8,))
    obs, mask = torch.rand(6, 4), torch.tensor([[True, True, False], [True, True, True]] * 3)
    loss, stats = distill_loss(student, teacher, obs, mask, value_coef=0.5)
    (s, v_s), (t, v_t) = student.distribution(obs, mask), teacher.distribution(obs, mask)
    kl, mse = torch.distributions.kl_divergence(t, s).mean(), ((v_s - v_t) ** 2).mean()
    assert loss.item() == pytest.approx((kl + 0.5 * mse).item(), rel=1e-5)
    assert set(stats) == {"distill/kl", "distill/value_mse", "distill/agree"}


def test_cli_passes_the_teacher_and_its_options(monkeypatch, capsys):
    calls = []

    def fake(teacher, cfg, name, **kw):
        calls.append((teacher, cfg, kw))
        raise SystemExit(0)

    monkeypatch.setattr(distill_module, "distill", fake)
    with pytest.raises(SystemExit):
        distill_module.main(["--teacher", "bot:search", "--beam", "2", "--k-ghosts", "3", "--budget-ms", "50",
                             "--ghosts", "g.jsonl", "--gamma", "0.9", "--gamma-mode", "step"])
    teacher, cfg, kw = calls[0]
    assert teacher == "bot:search" and (cfg.ppo.gamma, cfg.ppo.gamma_mode) == (0.9, "step")
    assert kw["bot_options"] == {"beam": 2, "k_ghosts": 3, "budget_ms": 50.0, "ghosts": "g.jsonl"}
    with pytest.raises(SystemExit):
        distill_module.main(["--teacher", "runs/x/best.pt"])
    assert calls[1][1].ppo == PPOParams(lr=1e-3, n_epochs=2) and not calls[1][2]["bot_options"]

    for argv, message in (
        (["--teacher", "bot:nope"], "unknown bot"),
        (["--teacher", "bot:greedy", "--from-rollouts", "runs/x"], "checkpoint teacher"),
        (["--teacher", "bot:greedy", "--beam", "2"], "--beam only work with --teacher bot:search"),
        (["--teacher", "runs/x/best.pt", "--beam", "2"], "--beam only work with"),
    ):
        with pytest.raises(SystemExit):
            distill_module.main(argv)
        assert message in capsys.readouterr().err
    assert len(calls) == 2


# --- the KL penalty in PPO ----------------------------------------------------------------------------------
def test_the_kl_coefficient_decays_linearly_to_zero():
    p = PPOParams(bc_kl_coef=0.4, bc_kl_updates=4)
    assert [p.bc_kl_coef_at(u) for u in range(6)] == pytest.approx([0.4, 0.3, 0.2, 0.1, 0.0, 0.0])
    assert PPOParams().bc_kl_coef == 0.0 and PPOParams().bc_kl_coef_at(0) == 0.0


def test_the_kl_penalty_is_validated(tmp_path):
    with pytest.raises(ValueError, match="init_from"):
        ExperimentConfig.from_flat(bc_kl_coef=0.1)
    with pytest.raises(ValueError, match="bc_kl_updates"):
        ExperimentConfig.from_flat(bc_kl_coef=0.1, bc_kl_updates=0, init_from="x.pt")
    with pytest.raises(ValueError, match=">= 0"):
        ExperimentConfig.from_flat(bc_kl_coef=-0.1, init_from="x.pt")
    cfg = tiny_cfg(tmp_path)
    cfg.ppo.bc_kl_coef = 0.1  # set behind from_flat's back
    with pytest.raises(ValueError, match="init_from"):
        train(cfg, "bad", log_fn=None)


def test_saved_configs_without_the_kl_keys_load_with_the_penalty_off(tmp_path):
    old = tiny_cfg(tmp_path).to_dict()
    del old["ppo"]["bc_kl_coef"], old["ppo"]["bc_kl_updates"]
    assert ExperimentConfig.from_dict(old) == tiny_cfg(tmp_path)
    (tmp_path / "config.yaml").write_text(json.dumps(old), encoding="utf-8")  # JSON is YAML
    assert check_resume_config(tmp_path, tiny_cfg(tmp_path)) == {}


def small_buffer(n_states=6, n_actions=4):
    torch.manual_seed(1)
    buf = RolloutBuffer(16, 2, n_states, n_actions, "cpu")
    buf.obs, buf.masks = torch.rand(16, 2, n_states), torch.ones(16, 2, n_actions, dtype=torch.bool)
    buf.masks[:, :, 3] = False
    buf.actions = torch.randint(0, 3, (16, 2))
    buf.log_probs = torch.full((16, 2), float(np.log(1 / 3)))
    buf.advantages, buf.returns = torch.randn(16, 2), torch.randn(16, 2)
    return buf


def updated(teacher, coef, epochs=1):
    torch.manual_seed(0)
    model = ActorCritic(6, 4, hidden=(16,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    buf, params = small_buffer(), PPOParams(n_epochs=epochs, minibatch_size=8)
    return model, buf, ppo_update(model, opt, buf, params, teacher=teacher, bc_kl_coef=coef)


def test_a_zero_coefficient_changes_nothing_and_asks_no_teacher():
    class Untouchable:
        def distribution(self, *a):
            raise AssertionError("the teacher was asked")

    plain, _, out = updated(None, 0.0)
    off, _, out_off = updated(Untouchable(), 0.0)
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), off.state_dict().values()))
    assert out == out_off and not any("bc_kl" in k for k in out)


def test_the_penalty_pulls_the_policy_toward_the_teacher():
    torch.manual_seed(5)
    teacher = ActorCritic(6, 4, hidden=(16,)).requires_grad_(False)
    before = {k: v.clone() for k, v in teacher.state_dict().items()}

    def kl(model, buf):
        obs, mask = buf.obs.flatten(0, 1), buf.masks.flatten(0, 1)
        with torch.no_grad():
            t, s = teacher.distribution(obs, mask)[0], model.distribution(obs, mask)[0]
        return torch.distributions.kl_divergence(t, s).mean().item()

    free, buf, _ = updated(teacher, 0.0, epochs=10)
    held, _, out = updated(teacher, 5.0, epochs=10)
    assert kl(held, buf) < 0.5 * kl(free, buf)
    assert out["loss/bc_kl_coef"] == 5.0 and out["loss/bc_kl"] > 0
    assert all(torch.equal(before[k], v) for k, v in teacher.state_dict().items())


@pytest.fixture(scope="module")
def student(tmp_path_factory):
    cfg = tiny_cfg(tmp_path_factory.mktemp("bc"))
    return distill("bot:greedy", cfg, "bc", iters=1, log_fn=None).run_dir / "checkpoints" / "latest.pt"


def test_resume_continues_the_decay_and_drops_the_teacher_when_it_ends(tmp_path, student, monkeypatch):
    module = sys.modules["agents.ppo.train"]  # `agents.ppo.train` the function hides the module
    loads = []
    real = module.load_teacher
    monkeypatch.setattr(module, "load_teacher", lambda *a: loads.append(1) or real(*a))
    kw = dict(init_from=str(student), bc_kl_coef=0.3, bc_kl_updates=3)
    train(tiny_cfg(tmp_path, n_updates=1, **kw), "ft", log_fn=None)
    res = train(tiny_cfg(tmp_path, n_updates=4, **kw), "ft", resume=True, log_fn=None)
    m = rows(res.run_dir)
    assert [r["update"] for r in m] == [0, 1, 2, 3] and len(loads) == 2
    assert [r.get("loss/bc_kl_coef") for r in m] == [pytest.approx(0.3), pytest.approx(0.2), pytest.approx(0.1), None]
    assert all("loss/bc_kl" in r for r in m[:3]) and "loss/bc_kl" not in m[3]
    assert 0 <= m[0]["loss/bc_kl"] < 0.5  # the policy starts as a copy of the teacher
    train(tiny_cfg(tmp_path, n_updates=5, **kw), "ft", resume=True, log_fn=None)
    assert len(loads) == 2  # decayed: not loaded again

    train(tiny_cfg(tmp_path, n_updates=1, init_from=str(student)), "off", log_fn=None)
    assert len(loads) == 2  # a plain warm start needs no teacher


def test_every_policy_is_held_to_the_teacher_with_several_policies_and_pbt(tmp_path, student):
    kw = dict(init_from=str(student), bc_kl_coef=0.3, bc_kl_updates=4)
    m = rows(train(tiny_cfg(tmp_path, n_policies=2, **kw), "duel", log_fn=None).run_dir)
    assert {"loss/bc_kl", "loss/p1/bc_kl", "loss/bc_kl_coef", "loss/p1/bc_kl_coef"} <= set(m[0])
    cfg = tiny_cfg(tmp_path, pbt_enabled=True, pbt_population=2, pbt_interval=1, pbt_h2h_episodes=1, max_rounds=3, **kw)
    with pytest.warns(UserWarning, match="no benchmark"):
        m = rows(train(cfg, "pbt", log_fn=None).run_dir)
    assert [r["loss/p1/bc_kl_coef"] for r in m] == pytest.approx([0.3, 0.225]) and m[0]["pbt/exploits"] == 1


def test_the_fine_tuning_config_differs_from_the_baseline_only_in_the_warm_start():
    experiments = ROOT / "configs" / "experiments"
    base, cfg = (load_config(experiments / f) for f in ("baseline-selfplay.yaml", "bc-finetune.yaml"))
    assert set(config_diff(base, cfg)) <= {"run.init_from", "ppo.bc_kl_coef", "ppo.bc_kl_updates"}
    assert cfg.run.init_from and cfg.ppo.bc_kl_coef > 0

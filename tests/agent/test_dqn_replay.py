"""n-step returns, the replay ring and the masked double-DQN target (agents/dqn), by hand."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.dqn import DuelingQNetwork, ReplayBuffer, double_q_target, dqn_step, n_step_targets  # noqa: E402
from agents.ppo import compute_gae  # noqa: E402


def window(rewards, dones, gammas):
    """One window as the (n, 1) columns n_step_targets takes -> (return, discount)."""
    col = [np.array(x, dtype=np.float32)[:, None] for x in (rewards, dones, gammas)]
    ret, disc = n_step_targets(*col)
    return ret[0], disc[0]


# --- n-step returns ------------------------------------------------------------------
def test_per_round_discount_applies_only_where_a_round_ended():
    # shop action, end turn (won), shop action: only the second step discounts what follows
    ret, disc = window([0.0, 1.0, 0.0], [0, 0, 0], [1.0, 0.9, 1.0])
    assert ret == pytest.approx(1.0) and disc == pytest.approx(0.9)
    # two round ends: the second reward is one round away, the bootstrap two
    ret, disc = window([1.0, 0.0, -1.0], [0, 0, 0], [0.9, 1.0, 0.9])
    assert ret == pytest.approx(1.0 - 0.9) and disc == pytest.approx(0.81)


def test_per_step_discount():
    ret, disc = window([1.0, 2.0, 4.0], [0, 0, 0], [0.5, 0.5, 0.5])
    assert ret == pytest.approx(1 + 1 + 1) and disc == pytest.approx(0.125)


@pytest.mark.parametrize("end, ret", [(0, 1.0), (1, 1.0 + 0.9 * 2.0), (2, 1.0 + 0.9 * 2.0 + 0.81 * 4.0)])
def test_a_window_stops_at_the_end_of_the_game(end, ret):
    # what comes after the done belongs to the next game: no reward and no bootstrap from it
    dones = [int(k == end) for k in range(3)]
    assert window([1.0, 2.0, 4.0], dones, [0.9, 0.9, 0.9]) == (pytest.approx(ret), 0.0)


def test_n_step_targets_match_the_monte_carlo_returns_of_compute_gae():
    rng = np.random.default_rng(0)
    rewards = rng.normal(size=(5, 200)).astype(np.float32)
    dones = rng.random((5, 200)) < 0.15
    gammas = np.where(rng.random((5, 200)) < 0.3, 0.9, 1.0).astype(np.float32)
    last = torch.as_tensor(rng.normal(size=200), dtype=torch.float32)
    ret, disc = n_step_targets(rewards, dones, gammas)
    _, gae = compute_gae(torch.as_tensor(rewards), torch.zeros(5, 200), torch.as_tensor(dones).float(), last,
                         torch.as_tensor(gammas), 1.0)
    assert torch.allclose(torch.as_tensor(ret) + torch.as_tensor(disc) * last, gae[0], atol=1e-5)


# --- the ring -------------------------------------------------------------------------
def fill(buf, steps, done_at=()):
    """Step k of env e: obs [k, e], action k % 3, reward k, mask with only actions k % 3 and 3 legal."""
    for k in steps:
        obs = np.array([[k, e] for e in range(buf.n_envs)], dtype=np.float32)
        masks = np.zeros((buf.n_envs, 4), dtype=bool)
        masks[:, [k % 3, 3]] = True
        done = np.full(buf.n_envs, k in done_at)
        buf.add(obs, masks, np.full(buf.n_envs, k % 3), np.full(buf.n_envs, float(k)), done, np.full(buf.n_envs, 1.0))


def test_samples_are_aligned_and_storage_is_compact():
    buf = ReplayBuffer(capacity=41, n_envs=2, n_states=2, n_actions=4, n_step=3)
    assert buf.rows == 20 and buf.masks.dtype == bool and buf.obs.dtype == np.float16
    fill(buf, range(10))
    assert len(buf) == 20
    b = buf.sample(500)
    k = b.obs[:, 0]
    assert set(k.tolist()) == set(range(7))  # the newest 3 rows have no s_{t+3} yet
    assert set(b.obs[:, 1].tolist()) == {0.0, 1.0}
    assert torch.equal(b.next_obs, torch.stack([k + 3, b.obs[:, 1]], 1))  # 3 steps on, the same env
    assert torch.equal(b.actions, k.long() % 3) and torch.equal(b.returns, 3 * k + 3)
    assert b.masks.gather(1, b.actions[:, None]).all()
    assert b.next_masks.gather(1, ((k.long() + 3) % 3)[:, None]).all() and (b.next_masks.sum(1) == 2).all()


@pytest.mark.parametrize("steps", [8, 9, 11, 13, 16, 27])
def test_windows_never_cross_the_write_head_after_wrapping(steps):
    buf = ReplayBuffer(capacity=8, n_envs=1, n_states=2, n_actions=4, n_step=3, seed=1)
    fill(buf, range(steps))
    assert len(buf) == 8
    b = buf.sample(400)
    k = b.obs[:, 0]
    assert set(k.tolist()) == set(range(steps - 8, steps - 3))  # every stored start with a full window, no other
    assert torch.equal(b.next_obs[:, 0], k + 3) and torch.equal(b.returns, 3 * k + 3)
    assert buf.newest_obs(3)[:, 0, 0].tolist() == [steps - 3, steps - 2, steps - 1]


def test_a_game_end_inside_a_stored_window_cuts_the_bootstrap():
    buf = ReplayBuffer(capacity=10, n_envs=1, n_states=2, n_actions=4, n_step=3)
    fill(buf, range(10), done_at={4})  # row 5 is the first state of the next game
    b = buf.window(np.arange(7), np.zeros(7, dtype=int))
    assert b.discounts.tolist() == [1, 1, 0, 0, 0, 1, 1]
    assert b.returns.tolist() == [0 + 1 + 2, 1 + 2 + 3, 2 + 3 + 4, 3 + 4, 4, 5 + 6 + 7, 6 + 7 + 8]


def test_too_small_or_too_empty_buffers_are_refused():
    with pytest.raises(ValueError, match="at least 4"):
        ReplayBuffer(capacity=6, n_envs=2, n_states=2, n_actions=4, n_step=3)
    buf = ReplayBuffer(capacity=10, n_envs=1, n_states=2, n_actions=4, n_step=3)
    fill(buf, range(3))
    with pytest.raises(ValueError, match="need 4"):
        buf.sample(1)
    fill(buf, range(3, 4))
    assert buf.sample(5).obs[:, 0].tolist() == [0.0] * 5


# --- the target -----------------------------------------------------------------------
def test_the_online_net_picks_among_legal_actions_and_the_target_net_values_the_pick():
    # action 0 is illegal and best in both networks; action 1 is the online net's best legal one,
    # action 2 the target net's
    mask = torch.tensor([[False, True, True]])
    online, target = torch.tensor([[100.0, 5.0, 4.0]]), torch.tensor([[100.0, 2.0, 7.0]])
    y = double_q_target(torch.tensor([1.0]), torch.tensor([0.5]), mask, online, target)
    assert y.tolist() == [1.0 + 0.5 * 2.0]  # not 100 (illegal), not 7 (a plain max over the target net)


def test_a_finished_game_is_never_bootstrapped_from():
    nan = torch.full((1, 3), float("nan"))  # the next game's state: whatever it holds must not matter
    y = double_q_target(torch.tensor([-1.0]), torch.tensor([0.0]), torch.ones(1, 3, dtype=torch.bool), nan, nan)
    assert y.tolist() == [-1.0]


def test_dqn_step_fits_only_the_taken_action_and_leaves_the_target_net_alone():
    torch.manual_seed(0)
    model, target = DuelingQNetwork(2, 4, hidden=(16,)), DuelingQNetwork(2, 4, hidden=(16,))
    before = {k: v.clone() for k, v in target.state_dict().items()}
    buf = ReplayBuffer(capacity=20, n_envs=1, n_states=2, n_actions=4, n_step=2)
    fill(buf, range(6))
    batch = buf.window(np.array([0]), np.array([0]))
    with torch.no_grad():
        q = model.q_values(batch.obs, batch.masks)[0, 0]
        pick = model.q_values(batch.next_obs, batch.next_masks).argmax(-1)
        y = 1.0 + target.q_values(batch.next_obs, batch.next_masks)[0, pick[0]]  # rewards 0 and 1, gamma 1
    stats = dqn_step(model, target, torch.optim.SGD(model.parameters(), lr=1e-3), batch, max_grad_norm=10.0)
    assert stats["dqn/q"] == pytest.approx(q.item()) and stats["dqn/target"] == pytest.approx(y.item())
    err = abs(q.item() - y.item())
    assert stats["dqn/loss"] == pytest.approx(0.5 * err**2 if err < 1 else err - 0.5, abs=1e-5)
    assert all(torch.equal(v, before[k]) for k, v in target.state_dict().items())
    assert all(p.grad is None for p in target.parameters())
    with torch.no_grad():
        assert abs(model.q_values(batch.obs, batch.masks)[0, 0].item() - y.item()) < err


# n = 1 learns the optimal values. n = 2 has no off-policy correction: the second action of a window is the random
# behaviour's, so Q(1, walk) = 0.9 (1 + 0.2) / 2 and Q(0, walk) = (0.9 * 0.2 + 0.81 * 1) / 2.
@pytest.mark.parametrize("n_step, walk", [(1, [0.81, 0.9, 1.0]), (2, [0.495, 0.54, 1.0])])
def test_it_solves_a_chain_whose_illegal_action_looks_best(n_step, walk):
    """States 0 -> 1 -> 2 -> end. Action 1 walks on (reward 1 at the end), action 0 gives up (reward 0.2, end).
    Action 2 is never legal. The discount is 0.9 per step."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity=2000, n_envs=4, n_states=3, n_actions=3, n_step=n_step)
    s = np.zeros(4, dtype=int)
    for _ in range(500):
        a = rng.integers(2, size=4)
        done = (a == 0) | (s == 2)
        reward = np.where(a == 0, 0.2, (s == 2) * 1.0)
        buf.add(np.eye(3)[s], np.tile([True, True, False], (4, 1)), a, reward, done, np.full(4, 0.9))
        s = np.where(done, 0, s + 1)
    model, target = DuelingQNetwork(3, 3, hidden=(32,)), DuelingQNetwork(3, 3, hidden=(32,))
    with torch.no_grad():
        model.advantage_head.bias[2] = 50.0  # the illegal action starts far ahead
    target.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for i in range(800):
        dqn_step(model, target, opt, buf.sample(128), max_grad_norm=10.0)
        if i % 25 == 24:
            target.load_state_dict(model.state_dict())
    q = model.q_values(torch.eye(3), torch.tensor([[True, True, False]]).expand(3, -1))
    assert q[:, 1].tolist() == pytest.approx(walk, abs=0.1)
    assert q[:, 0].tolist() == pytest.approx([0.2] * 3, abs=0.1)
    assert q.argmax(-1).tolist() == [1, 1, 1]

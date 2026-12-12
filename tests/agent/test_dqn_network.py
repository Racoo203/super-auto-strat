"""The dueling Q-network (agents/dqn/network.py) and how it plugs into the PPO package's tools."""

import pytest

torch = pytest.importorskip("torch")

from agents.dqn import DuelingQNetwork, dueling_q  # noqa: E402
from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, build_model, load_checkpoint, load_weights, save_checkpoint, train,
)
from agents.ppo.core.diagnostics import network_diagnostics  # noqa: E402
from agents.ppo.core.network import MASKED_LOGIT  # noqa: E402

N_STATES, N_ACTIONS = 6, 5


def q_net(**kw):
    torch.manual_seed(0)
    cfg = ExperimentConfig.from_flat(**{"arch": "dueling", "hidden": (16, 16), **kw})
    return build_model(cfg, N_STATES, N_ACTIONS)


def random_masks(n):
    mask = torch.rand(n, N_ACTIONS) < 0.5
    mask[:, -1] = True  # like end_turn: something is always legal
    return mask


def test_the_dueling_mean_is_over_legal_actions_only():
    value = torch.tensor([1.0, 1.0])
    adv = torch.tensor([[2.0, 4.0, 100.0], [2.0, 4.0, 6.0]])  # row 0: action 2 is illegal, its 100 must not count
    mask = torch.tensor([[True, True, False], [True, True, True]])
    q = dueling_q(value, adv, mask)
    assert q.tolist() == [[0.0, 2.0, MASKED_LOGIT], [-1.0, 1.0, 3.0]]


def test_illegal_advantages_change_nothing_and_get_no_gradient():
    value, adv = torch.zeros(1), torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    mask = torch.tensor([[True, False, True]])
    q = dueling_q(value, adv, mask)
    bumped = dueling_q(value, adv + torch.tensor([[0.0, 50.0, 0.0]]), mask)
    assert torch.equal(q, bumped)
    q[0, 0].backward()
    assert adv.grad.tolist() == [[0.5, 0.0, -0.5]]


@pytest.mark.parametrize("shared_trunk", [True, False])
def test_it_is_built_by_arch_and_plays_its_greedy_policy(shared_trunk):
    model = q_net(shared_trunk=shared_trunk)
    assert isinstance(model, DuelingQNetwork) and isinstance(model, ActorCritic)
    obs, mask = torch.rand(64, N_STATES), random_masks(64)
    q = model.q_values(obs, mask)
    dist, value = model.distribution(obs, mask)
    assert torch.equal(value, q.max(-1).values)  # the value it reports: the best legal Q
    assert torch.equal(dist.probs.argmax(-1), q.argmax(-1))
    assert (dist.probs[~mask] == 0).all()
    # sampling costs next to nothing by the network's own estimate (the module doc's bound)
    assert ((dist.probs * q.where(mask, torch.zeros(()))).sum(-1) >= value - 0.005).all()
    action, log_prob, v = model.act(obs, mask)
    assert mask.gather(1, action[:, None]).all() and torch.isfinite(log_prob).all() and torch.equal(v, value)


def test_a_clearly_best_action_is_always_sampled():
    model = q_net()
    with torch.no_grad():  # Q = the advantage bias, centred: 0.05 apart
        model.advantage_head.weight.zero_()
        model.advantage_head.bias.copy_(torch.arange(N_ACTIONS) * 0.05)
    mask = torch.tensor([[True, True, True, False, False]]).expand(500, -1)
    action, _, _ = model.act(torch.rand(500, N_STATES), mask)
    assert (action == 2).all()


def test_checkpoints_round_trip_and_do_not_load_into_an_actor_critic(tmp_path):
    cfg = ExperimentConfig.from_flat(arch="dueling", hidden=(16, 16))
    path = save_checkpoint(tmp_path / "q.pt", q_net(), None, cfg, update=3)
    model, got, _ = load_checkpoint(path, device="cpu")
    obs, mask = torch.rand(4, N_STATES), random_masks(4)
    assert got == cfg and torch.equal(model.q_values(obs, mask), q_net().q_values(obs, mask))
    actor_critic = ActorCritic(N_STATES, N_ACTIONS, hidden=(16, 16))  # the same sizes
    with pytest.raises(ValueError, match="doesn't fit this network"):
        load_weights(path, [actor_critic], device="cpu")


def test_diagnostics_measure_the_q_network():
    d = network_diagnostics(q_net(), torch.rand(32, N_STATES))
    assert {"diag/dormant/l0", "diag/dormant/l1", "diag/srank", "diag/srank_frac", "diag/params"} <= set(d)
    assert "diag/srank_value" in network_diagnostics(q_net(shared_trunk=False), torch.rand(32, N_STATES))


def test_ppo_and_distillation_refuse_a_q_network(tmp_path):
    from agents.ppo.analysis.distill import distill

    cfg = ExperimentConfig.from_flat(arch="dueling", hidden=(16,), runs_dir=str(tmp_path))
    with pytest.raises(ValueError, match="agents.dqn.run"):
        train(cfg, "ppo-on-q", log_fn=None)
    with pytest.raises(ValueError, match="agents.dqn.run"):
        distill("bot:greedy", cfg, "student", log_fn=None)
    assert not list(tmp_path.iterdir())  # refused before anything was written

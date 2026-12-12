"""Network-capacity diagnostics (agents/ppo/core/diagnostics.py) on networks with known answers."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, PPOParams, RolloutBuffer, load_metrics, load_runs, ppo_update, train,
)
from agents.ppo.core.diagnostics import (  # noqa: E402
    MAX_SAMPLES, dormant_fraction, effective_rank, network_diagnostics, param_count,
)

N_STATES, N_ACTIONS = 6, 4


def toy(dead=((), ())):
    """hidden (8, 4) with every unit alive on positive observations, except the listed ones."""
    model = ActorCritic(N_STATES, N_ACTIONS, hidden=(8, 4))
    with torch.no_grad():
        for layer, units in zip((model.trunk[0], model.trunk[2]), dead):
            layer.weight.abs_().add_(0.1)
            layer.bias.fill_(0.1)
            for u in units:
                layer.weight[u] = 0
                layer.bias[u] = -1.0  # ReLU(-1) = 0 whatever the input
    return model


def test_dormant_fraction_compares_each_unit_with_its_layer_mean():
    # means 1, 1, 0.01, 0: layer mean 0.5025, threshold 0.0126
    a = torch.tensor([[1.0, -1.0, 0.01, 0.0]]).repeat(5, 1)
    assert dormant_fraction(a) == 0.5
    assert dormant_fraction(a, tau=0.001) == 0.25
    assert dormant_fraction(torch.zeros(5, 4)) == 1.0
    assert dormant_fraction(torch.ones(2, 3, 4)) == 0.0  # extra leading dims are pooled


def test_effective_rank_of_known_matrices():
    assert effective_rank(torch.eye(10)) == 10
    assert effective_rank(torch.ones(20, 5)) == 1
    assert effective_rank(torch.zeros(20, 5)) == 0
    # singular values 100, 1, 0.1: the first holds 98.9% of the mass, the first two 99.9%
    assert effective_rank(torch.diag(torch.tensor([100.0, 1.0, 0.1]))) == 2


def test_known_dead_units_are_counted_per_layer():
    obs = torch.rand(32, N_STATES)
    alive = network_diagnostics(toy(), obs)
    assert alive["diag/dormant/l0"] == alive["diag/dormant/l1"] == alive["diag/dormant_frac"] == 0

    d = network_diagnostics(toy(dead=((0, 3), (1,))), obs)
    assert d["diag/dormant/l0"] == 2 / 8 and d["diag/dormant/l1"] == 1 / 4
    assert d["diag/dormant_frac"] == pytest.approx(3 / 12)
    assert d["diag/srank"] <= 3 and d["diag/srank_frac"] == d["diag/srank"] / 4


def test_diagnostics_leave_the_network_and_the_rng_alone():
    model, obs = toy(), torch.rand(3, 5, N_STATES)  # (T, N, n_states), as in the buffer
    before, rng = model(obs.reshape(-1, N_STATES))[0].detach(), torch.get_rng_state()
    d = network_diagnostics(model, obs, prefix="diag/p1/")
    assert torch.equal(before, model(obs.reshape(-1, N_STATES))[0]) and torch.equal(rng, torch.get_rng_state())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    assert all(p.grad is None for p in model.parameters())
    assert all(k.startswith("diag/p1/") for k in d)
    assert d["diag/p1/params"] == param_count(model) == sum(p.numel() for p in model.parameters())


def test_large_batches_are_subsampled():
    seen = []
    model = toy()
    model.trunk[0].register_forward_hook(lambda m, i, o: seen.append(len(o)))
    network_diagnostics(model, torch.rand(MAX_SAMPLES * 2, N_STATES))
    assert seen == [MAX_SAMPLES]


def test_networks_without_heads_or_activations_still_report_params():
    assert set(network_diagnostics(nn.Linear(3, 2), torch.rand(4, 3))) == {"diag/params"}


def tiny_cfg(tmp_path, **kw):
    return ExperimentConfig.from_flat({**dict(
        n_envs=4, n_steps=8, n_updates=3, minibatch_size=16, hidden=(16, 8), async_envs=False,
        eval_every=2, eval_episodes=1, checkpoint_every=0, runs_dir=str(tmp_path)), **kw})


def test_training_logs_diagnostics_at_each_eval(tmp_path):
    result = train(tiny_cfg(tmp_path), "diag", log_fn=None)
    m = load_metrics(result.run_dir)
    per_eval = ["diag/dormant/l0", "diag/dormant/l1", "diag/dormant_frac", "diag/srank", "diag/srank_frac", "diag/params"]
    for k in per_eval:
        assert list(m[k].notna()) == [False, True, True], k  # evals: update 1 and the last one
    assert m["diag/params"].iloc[-1] == param_count(result.model)
    assert m["diag/grad_norm"].notna().all() and (m["diag/grad_norm"] > 0).all()
    assert load_runs(runs_dir=str(tmp_path)).iloc[-1]["user_attrs_n_params"] == param_count(result.model)


def test_each_policy_logs_its_own_diagnostics(tmp_path):
    m = load_metrics(train(tiny_cfg(tmp_path, n_policies=2, n_updates=1), "duel", log_fn=None).run_dir)
    for k in ("grad_norm", "dormant_frac", "srank", "params"):
        assert {f"diag/{k}", f"diag/p1/{k}"} <= set(m.columns)
    assert {"loss/policy", "loss/p1/policy"} <= set(m.columns)


def test_grad_norm_is_measured_before_clipping():
    torch.manual_seed(0)
    norms = []
    for max_grad_norm in (1e-6, 1e6):
        torch.manual_seed(1)
        model = ActorCritic(N_STATES, N_ACTIONS, hidden=(8,))
        buf = RolloutBuffer(4, 2, N_STATES, N_ACTIONS, "cpu")
        buf.obs.uniform_()
        buf.masks.fill_(True)
        buf.log_probs.fill_(-1.4)
        buf.advantages.normal_()
        buf.returns.normal_()
        params = PPOParams(n_epochs=1, minibatch_size=8, max_grad_norm=max_grad_norm)
        norms.append(ppo_update(model, torch.optim.Adam(model.parameters()), buf, params)["diag/grad_norm"])
    assert norms[0] == pytest.approx(norms[1]) and norms[0] > 1e-3

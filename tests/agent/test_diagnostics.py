"""Network-capacity diagnostics (agents/ppo/core/diagnostics.py) on networks with known answers."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from agents.ppo import ActorCritic  # noqa: E402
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

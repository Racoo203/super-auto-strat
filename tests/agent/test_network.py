"""Architectures (agents/ppo/core/network.py): the MLP with a shared or separate value trunk, and SimBa."""

import pytest

torch = pytest.importorskip("torch")

from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, build_model, load_checkpoint, load_metrics, load_weights, save_checkpoint, train,
)
from agents.ppo.core.diagnostics import network_diagnostics, param_count  # noqa: E402

N_STATES, N_ACTIONS = 6, 4


def build(**kw):
    return build_model(ExperimentConfig.from_flat(**{"hidden": (16, 16), **kw}), N_STATES, N_ACTIONS)


def has_grad(module) -> bool:
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def tiny_cfg(tmp_path, **kw):
    return ExperimentConfig.from_flat({**dict(
        n_envs=2, n_steps=16, n_updates=2, minibatch_size=16, hidden=(16, 16), async_envs=False,
        eval_every=2, eval_episodes=1, checkpoint_every=0, runs_dir=str(tmp_path)), **kw})


def test_the_default_network_keeps_its_parameter_names():
    # checkpoints saved before run.shared_trunk existed must keep loading
    assert list(ActorCritic(N_STATES, N_ACTIONS, hidden=(8, 8)).state_dict()) == [
        "trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias",
        "policy_head.weight", "policy_head.bias", "value_head.weight", "value_head.bias"]


@pytest.mark.parametrize("shared", [True, False])
def test_the_value_loss_reaches_the_policy_trunk_only_when_shared(shared):
    model = build(shared_trunk=shared)
    _, value = model(torch.rand(5, N_STATES))
    value.sum().backward()
    assert has_grad(model.trunk) == shared
    assert (model.value_trunk is None) == shared


def test_a_separate_value_trunk_is_measured_too():
    d = network_diagnostics(build(shared_trunk=False), torch.rand(20, N_STATES))
    assert {"diag/dormant/l0", "diag/dormant/l1", "diag/dormant/v0", "diag/dormant/v1",
            "diag/srank", "diag/srank_value", "diag/srank_value_frac"} <= set(d)
    assert "diag/srank_value" not in network_diagnostics(build(), torch.rand(20, N_STATES))


def test_init_from_takes_trunk_sharing_from_the_checkpoint(tmp_path):
    from agents.ppo.cli.run import build_config, parse_args

    cfg = ExperimentConfig.from_flat(hidden=(16, 16), shared_trunk=False)
    path = save_checkpoint(tmp_path / "c.pt", build_model(cfg, N_STATES, N_ACTIONS), None, cfg, update=0)
    got = build_config(parse_args([f"run.init_from={path.as_posix()}"]))
    assert got.run.shared_trunk is False and got.run.hidden == (16, 16)
    load_weights(path, [build_model(got, N_STATES, N_ACTIONS)], device="cpu")
    with pytest.raises(ValueError, match="shared_trunk"):
        load_weights(path, [build()], device="cpu")

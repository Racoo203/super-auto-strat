"""Architectures (agents/ppo/core/network.py): the MLP with a shared or separate value trunk, and SimBa."""

import pytest

torch = pytest.importorskip("torch")

from agents.ppo import (  # noqa: E402
    ActorCritic, ExperimentConfig, PPOParams, RolloutBuffer, build_model, load_checkpoint, load_metrics, load_weights,
    ppo_update, save_checkpoint, train,
)
from agents.ppo.core.diagnostics import network_diagnostics, param_count  # noqa: E402
from agents.ppo.core.network import RunningNorm  # noqa: E402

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


# --- SimBa -----------------------------------------------------------------------------------------
def test_simba_shapes_blocks_and_mask():
    model = build(arch="simba", hidden=(8, 8, 8))
    obs, mask = torch.rand(50, N_STATES), torch.tensor([True, False, True, False]).expand(50, -1)
    logits, value = model(obs)
    assert logits.shape == (50, N_ACTIONS) and value.shape == (50,)
    assert set(model.act(obs, mask)[0].tolist()) <= {0, 2}
    d = network_diagnostics(model, obs)
    assert {k for k in d if "/dormant/" in k} == {"diag/dormant/l0", "diag/dormant/l1", "diag/dormant/l2"}
    two = build(arch="simba", hidden=(8, 8))
    assert param_count(model) - param_count(two) == 16 + (8 * 32 + 32) + (32 * 8 + 8)  # one block


@pytest.mark.parametrize("hidden", [(16, 8), ()])
def test_simba_needs_one_width_per_block(hidden):
    with pytest.raises(ValueError, match="once per block"):
        build(arch="simba", hidden=hidden)


def test_running_norm_matches_the_statistics_of_everything_it_saw():
    torch.manual_seed(0)  # no value of x[:5] beyond the clip
    norm = RunningNorm(3)
    x = torch.randn(90, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([0.0, 2.0, -1.0])
    assert torch.allclose(norm(x[:5]), x[:5], atol=1e-3)  # nothing seen yet: the identity
    for batch in (x[:10], x[10:60].reshape(5, 10, 3), x[60:]):
        norm.update(batch)
    assert torch.allclose(norm.mean, x.mean(0), atol=1e-5)
    assert torch.allclose(norm.var, x.var(0, correction=0), rtol=1e-4)
    assert int(norm.count) == 90
    assert norm(torch.full((1, 3), 1e6)).max() == 10  # clipped


def test_simba_statistics_only_change_after_the_ppo_update():
    torch.manual_seed(0)
    model = build(arch="simba", hidden=(8, 8))
    buf = RolloutBuffer(8, 2, N_STATES, N_ACTIONS, "cpu")
    mask = torch.ones(2, N_ACTIONS, dtype=torch.bool)
    for _ in range(8):
        obs = torch.rand(2, N_STATES)
        buf.add(obs, mask, *model.act(obs, mask), torch.zeros(2), torch.zeros(2))
    assert int(model.obs_norm.count) == 0  # acting doesn't touch them
    buf.advantages.normal_()
    buf.returns.normal_()
    counts = []
    model.policy_head.register_forward_hook(lambda *_: counts.append(int(model.obs_norm.count)))
    out = ppo_update(model, torch.optim.SGD(model.parameters(), lr=0.0), buf, PPOParams(minibatch_size=4))
    assert set(counts) == {0} and out["loss/approx_kl"] == pytest.approx(0, abs=1e-6)  # same inputs, same policy
    assert int(model.obs_norm.count) == 16
    assert torch.allclose(model.obs_norm.mean, buf.obs.reshape(-1, N_STATES).mean(0), atol=1e-6)


def test_simba_trains_resumes_and_warm_starts_with_its_statistics(tmp_path):
    cfg = tiny_cfg(tmp_path, arch="simba")
    first = train(cfg, "s", log_fn=None)
    latest = first.run_dir / "checkpoints" / "latest.pt"
    assert int(load_checkpoint(latest, device="cpu")[0].obs_norm.count) == 2 * 32
    second = train(cfg.with_flat(n_updates=3), "s", log_fn=None, resume=True)
    assert int(second.model.obs_norm.count) == 3 * 32
    assert load_metrics(second.run_dir)["diag/srank"].notna().any()
    warm = train(cfg.with_flat(n_updates=1, init_from=str(latest)), "warm", log_fn=None)
    assert int(warm.model.obs_norm.count) == 4 * 32


def test_distilling_into_simba_fills_its_statistics(tmp_path):
    from agents.ppo.analysis.distill import distill

    teacher = train(tiny_cfg(tmp_path, n_updates=1), "teacher", log_fn=None)
    student = distill(teacher.run_dir / "checkpoints" / "latest.pt", tiny_cfg(tmp_path, arch="simba", eval_episodes=0),
                      "student", iters=2, log_fn=None)
    assert int(student.model.obs_norm.count) == 2 * 32

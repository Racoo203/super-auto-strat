import pytest

torch = pytest.importorskip("torch")

from agents.ppo import (  # noqa: E402
    ActorCritic, EpisodeTracker, ExperimentConfig, PPOParams, RolloutBuffer, collect_rollout, compute_gae,
    make_vec_env, pg_loss, policy_loss, ppo_clip_loss, ppo_update,
)
from agents.ppo.train import seat_gae_lambda  # noqa: E402

N_STATES, N_ACTIONS = 8, 5


def small_model():
    torch.manual_seed(0)
    return ActorCritic(N_STATES, N_ACTIONS, hidden=(16,))


def test_masked_actions_are_never_sampled():
    model = small_model()
    obs = torch.rand(256, N_STATES)
    mask = torch.zeros(256, N_ACTIONS, dtype=torch.bool)
    mask[:, [1, 3]] = True
    action, log_prob, value = model.act(obs, mask)
    assert set(action.tolist()) <= {1, 3}
    assert action.shape == log_prob.shape == value.shape == (256,)


def test_masked_probs_sum_to_one_over_legal_actions():
    model = small_model()
    mask = torch.tensor([[True, False, True, False, False]])
    dist, _ = model.distribution(torch.rand(1, N_STATES), mask)
    assert dist.probs[0, [0, 2]].sum().item() == pytest.approx(1.0)
    assert torch.isfinite(dist.entropy()).all()


def test_clip_loss_equals_minus_mean_advantage_when_policy_unchanged():
    logp = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    adv = torch.tensor([1.0, -2.0, 0.5])
    assert ppo_clip_loss(logp, logp, adv).item() == pytest.approx(-adv.mean().item())


def test_clip_loss_clips_large_ratios():
    old = torch.log(torch.tensor([0.1]))
    new = torch.log(torch.tensor([0.9]))  # ratio 9, positive advantage -> clipped to 1.2
    assert ppo_clip_loss(new, old, torch.tensor([1.0]), epsilon=0.2).item() == pytest.approx(-1.2)


def test_clip_loss_rejects_mismatched_shapes():
    with pytest.raises(AssertionError):
        ppo_clip_loss(torch.zeros(4), torch.zeros(4), torch.zeros(4, 1))


def test_clip_loss_trains_with_adam():
    model = small_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    obs, mask = torch.rand(32, N_STATES), torch.ones(32, N_ACTIONS, dtype=torch.bool)
    actions, old_logp, _ = model.act(obs, mask)
    adv = torch.randn(32)
    losses = []
    for _ in range(5):
        dist, _ = model.distribution(obs, mask)
        loss = ppo_clip_loss(dist.log_prob(actions), old_logp, adv)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_minibatches_cover_every_sample_once():
    buf = RolloutBuffer(n_steps=4, n_envs=3, n_states=N_STATES, n_actions=N_ACTIONS, device="cpu")
    buf.actions = torch.arange(12).reshape(4, 3)
    seen = torch.cat([mb["actions"] for mb in buf.minibatches(5)])
    assert sorted(seen.tolist()) == list(range(12))


def test_episode_tracker_reports_finished_episodes():
    import numpy as np

    tr = EpisodeTracker(2)
    tr.update(np.array([1.0, 0.5]), np.array([False, True]))
    tr.update(np.array([1.0, 0.0]), np.array([True, False]))
    assert [(e.ret, e.length) for e in tr.pop()] == [(0.5, 1), (2.0, 2)]
    assert tr.pop() == []


def test_episode_tracker_reads_game_result_from_final_info():
    import numpy as np

    tr = EpisodeTracker(2)
    final = {
        "won": np.array([False, True]), "wins": np.array([0, 10]), "losses": np.array([0, 3]),
        "lives": np.array([0, 2]), "round": np.array([0, 14]), "_wins": np.array([False, True]),
    }
    tr.update(np.array([0.0, 1.0]), np.array([False, True]), {"final_info": final})
    (ep,) = tr.pop()
    assert ep.won and ep.wins == 10 and ep.losses == 3 and ep.lives == 2 and ep.rounds == 14


def test_collect_rollout_fills_buffer_from_parallel_envs():
    envs, obs, mask = make_vec_env(2, async_envs=False, seed=0)
    n_states, n_actions = envs.single_observation_space.shape[0], int(envs.single_action_space.n)
    model = ActorCritic(n_states, n_actions, hidden=(16,))
    buf = RolloutBuffer(8, 2, n_states, n_actions, "cpu")
    obs, mask, last_value = collect_rollout(envs, model, buf, obs, mask, "cpu")
    envs.close()
    assert buf.full and last_value.shape == (2,)
    taken = buf.masks.gather(-1, buf.actions.unsqueeze(-1)).squeeze(-1)
    assert taken.all()  # every stored action was legal under its stored mask
    assert (buf.gammas == 0.99).all()  # gamma_mode="step": the same discount on every step


def test_step_gammas_round_mode_discounts_only_round_ends():
    import numpy as np
    from agents.ppo.core.rollout import step_gammas

    # env 0 ended a round, env 1 took a shop action, env 2's round ended the game (final_info)
    info = {
        "round_end": np.array([True, False, False]), "_round_end": np.array([True, False, False]),
        "final_info": {"round_end": np.array([False, False, True]), "_round_end": np.array([False, False, True])},
    }
    assert step_gammas(info, 3, 0.9, "round").tolist() == pytest.approx([0.9, 1.0, 0.9])
    assert step_gammas(info, 3, 0.9, "step").tolist() == pytest.approx([0.9, 0.9, 0.9])
    assert step_gammas({}, 2, 0.9, "round").tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        step_gammas(info, 3, 0.9, "turn")


def test_collect_rollout_round_mode_marks_round_ends():
    envs, obs, mask = make_vec_env(2, async_envs=False, seed=0)
    n_states, n_actions = envs.single_observation_space.shape[0], int(envs.single_action_space.n)
    buf = RolloutBuffer(64, 2, n_states, n_actions, "cpu")
    collect_rollout(envs, ActorCritic(n_states, n_actions, hidden=(16,)), buf, obs, mask, "cpu",
                    gamma=0.9, gamma_mode="round")
    envs.close()
    discounted = buf.gammas < 1.0
    assert torch.isclose(buf.gammas, torch.tensor(0.9)).logical_or(buf.gammas == 1.0).all()
    assert discounted.any()  # 64 steps: some round ended
    assert (buf.rewards[~discounted & (buf.dones == 0)] <= 0).all()  # battle rewards only at round ends


def test_compute_gae():
    """Hand-computed: T=3, N=1, gamma=0.9, lambda=0.8, episode ends at t=1."""
    rewards = torch.tensor([[1.0], [0.0], [1.0]])
    values = torch.tensor([[0.5], [0.5], [0.5]])
    dones = torch.tensor([[0.0], [1.0], [0.0]])
    last_value = torch.tensor([2.0])
    try:
        adv, ret = compute_gae(rewards, values, dones, last_value, 0.9, 0.8)
    except NotImplementedError:
        pytest.skip("compute_gae not implemented yet")
    assert adv.squeeze(-1).tolist() == pytest.approx([0.59, -0.5, 2.3])
    assert ret.squeeze(-1).tolist() == pytest.approx([1.09, 0.0, 2.8])


def test_compute_gae_gamma_tensor_of_equal_entries_matches_scalar():
    g = torch.Generator().manual_seed(0)
    rewards, values = torch.randn(16, 3, generator=g), torch.randn(16, 3, generator=g)
    dones = (torch.rand(16, 3, generator=g) < 0.2).float()
    last_value = torch.randn(3, generator=g)
    adv_s, ret_s = compute_gae(rewards, values, dones, last_value, 0.97, 0.9)
    adv_t, ret_t = compute_gae(rewards, values, dones, last_value, torch.full((16, 3), 0.97), 0.9)
    assert torch.allclose(adv_s, adv_t) and torch.allclose(ret_s, ret_t)


def test_compute_gae_discounts_only_at_round_ends():
    """Hand-computed: T=3, N=1, lambda=0.5; step 1 ends a round (gamma 0.9), the others are shop
    actions (gamma 1.0), no episode end:
        t=2: delta = 0 + 1.0*1.0 - 0.6 = 0.4                A = 0.4
        t=1: delta = -1 + 0.9*0.6 - 0.4 = -0.86             A = -0.86 + 0.9*0.5*0.4 = -0.68
        t=0: delta = 0 + 1.0*0.4 - 0.2 = 0.2                A = 0.2 + 1.0*0.5*(-0.68) = -0.14
    """
    rewards = torch.tensor([[0.0], [-1.0], [0.0]])
    values = torch.tensor([[0.2], [0.4], [0.6]])
    dones = torch.zeros(3, 1)
    gammas = torch.tensor([[1.0], [0.9], [1.0]])
    adv, ret = compute_gae(rewards, values, dones, torch.tensor([1.0]), gammas, 0.5)
    assert adv.squeeze(-1).tolist() == pytest.approx([-0.14, -0.68, 0.4])
    assert ret.squeeze(-1).tolist() == pytest.approx([0.06, -0.28, 1.0])


# --- several policies --------------------------------------------------------------------
def biased_model(action: int):
    """A model that strongly prefers `action` (and has value = action)."""
    m = small_model()
    with torch.no_grad():
        m.policy_head.weight.zero_()
        m.policy_head.bias.fill_(-10.0)
        m.policy_head.bias[action] = 10.0
        m.value_head.weight.zero_()
        m.value_head.bias.fill_(float(action))
    return m


def test_policy_set_routes_each_seat_to_its_policy():
    from agents.ppo import PolicySet, seat_policies

    seats = seat_policies(6, 2)
    assert seats.tolist() == [0, 1, 0, 1, 0, 1]
    ps = PolicySet([biased_model(1), biased_model(3)], seats)
    obs, mask = torch.rand(6, N_STATES), torch.ones(6, N_ACTIONS, dtype=torch.bool)
    action, log_prob, value = ps.act(obs, mask)
    assert action.tolist() == [1, 3, 1, 3, 1, 3]
    assert value.tolist() == pytest.approx([1, 3, 1, 3, 1, 3])
    assert ps.value(obs).tolist() == pytest.approx([1, 3, 1, 3, 1, 3])
    assert ps.seats(1).tolist() == [1, 3, 5]


def test_seat_policies_rejects_more_policies_than_envs():
    from agents.ppo import seat_policies

    with pytest.raises(ValueError):
        seat_policies(2, 3)


def test_minibatches_can_be_restricted_to_some_envs():
    buf = RolloutBuffer(n_steps=4, n_envs=3, n_states=N_STATES, n_actions=N_ACTIONS, device="cpu")
    buf.actions = torch.arange(12).reshape(4, 3)  # column j holds j, j+3, j+6, j+9
    seen = torch.cat([mb["actions"] for mb in buf.minibatches(3, envs=[0, 2])])
    assert sorted(seen.tolist()) == [0, 2, 3, 5, 6, 8, 9, 11]


def test_minibatch_size_0_is_the_whole_batch():
    buf = RolloutBuffer(n_steps=4, n_envs=3, n_states=N_STATES, n_actions=N_ACTIONS, device="cpu")
    buf.actions = torch.arange(12).reshape(4, 3)
    (mb,) = buf.minibatches(0)
    assert sorted(mb["actions"].tolist()) == list(range(12))
    (mine,) = buf.minibatches(0, envs=[1])
    assert sorted(mine["actions"].tolist()) == [1, 4, 7, 10]


# --- ppo_update: divergence guard ---------------------------------------------------------
def filled_buffer(n_steps=2, n_envs=2):
    buf = RolloutBuffer(n_steps=n_steps, n_envs=n_envs, n_states=N_STATES, n_actions=N_ACTIONS, device="cpu")
    buf.obs = torch.rand(n_steps, n_envs, N_STATES)
    buf.masks = torch.ones(n_steps, n_envs, N_ACTIONS, dtype=torch.bool)
    buf.actions = torch.zeros(n_steps, n_envs, dtype=torch.long)
    buf.log_probs = torch.zeros(n_steps, n_envs)
    buf.advantages = torch.randn(n_steps, n_envs)
    buf.returns = torch.zeros(n_steps, n_envs)
    return buf


def test_ppo_update_raises_on_non_finite_loss():
    model = small_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    cfg = PPOParams(n_epochs=1, minibatch_size=4, normalize_advantage=False)
    buf = filled_buffer()
    buf.returns[:] = float("inf")  # value loss, and so the total loss, becomes non-finite

    with pytest.raises(FloatingPointError):
        ppo_update(model, opt, buf, cfg)


def test_normalize_advantage_shrinks_the_policy_loss_toward_zero_mean():
    """Same model, obs, actions and (unnormalized) advantages; only normalize_advantage differs.
    Advantages here have mean 25, so leaving them raw should give a much larger-magnitude policy
    loss than standardizing them to mean 0 first."""
    buf = filled_buffer()
    buf.advantages[:] = torch.tensor([[10.0, 20.0], [30.0, 40.0]])

    model_a = small_model()
    normalized = ppo_update(model_a, torch.optim.Adam(model_a.parameters()), buf,
                             PPOParams(n_epochs=1, minibatch_size=4, normalize_advantage=True))
    model_b = small_model()
    raw = ppo_update(model_b, torch.optim.Adam(model_b.parameters()), buf,
                      PPOParams(n_epochs=1, minibatch_size=4, normalize_advantage=False))

    assert abs(normalized["loss/policy"]) < abs(raw["loss/policy"])


# --- ppo.algo: the vanilla policy-gradient baselines ----------------------------------------
def pg_rollout():
    """Three steps of one env; the last ends the game. Gammas as in gamma_mode="round"."""
    buf = filled_buffer(n_steps=3, n_envs=1)
    buf.actions = torch.tensor([[0], [3], [1]])
    buf.rewards = torch.tensor([[1.0], [0.0], [2.0]])
    buf.gammas = torch.tensor([[1.0], [0.5], [0.5]])
    buf.dones = torch.tensor([[0.0], [0.0], [1.0]])
    buf.values = torch.tensor([[0.5], [-1.0], [0.25]])
    return buf


def test_reinforce_update_loss_is_minus_logp_times_normalised_mc_advantage():
    import numpy as np

    # stored settings that would change the result if reinforce didn't override them
    params = PPOParams(algo="reinforce", gae_lambda=0.3, n_epochs=4, minibatch_size=1)
    buf, model = pg_rollout(), small_model()
    lam = seat_gae_lambda([params], np.zeros(1, dtype=int))
    buf.advantages, buf.returns = compute_gae(
        buf.rewards, buf.values, buf.dones, torch.tensor([99.0]), buf.gammas, lam)  # done: 99 is never used

    # G_2 = 2, G_1 = 0 + 0.5 * 2 = 1, G_0 = 1 + 1 * 1 = 2; A = G - V
    assert buf.returns.flatten().tolist() == pytest.approx([2.0, 1.0, 2.0])
    adv = torch.tensor([1.5, 2.0, 1.75])
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    with torch.no_grad():
        logp = model.distribution(buf.obs[:, 0], buf.masks[:, 0])[0].log_prob(buf.actions[:, 0])
    out = ppo_update(model, torch.optim.Adam(model.parameters(), lr=1e-3), buf, params)
    assert out["loss/policy"] == pytest.approx(-(logp * adv).mean().item(), abs=1e-6)


@pytest.mark.parametrize("algo, steps", [("ppo", 2 * 4), ("a2c", 1), ("reinforce", 1)])
def test_vanilla_algos_take_one_optimizer_step_per_update(algo, steps):
    model = small_model()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    calls = []
    opt.register_step_post_hook(lambda *_: calls.append(1))
    ppo_update(model, opt, filled_buffer(n_steps=4, n_envs=2), PPOParams(algo=algo, n_epochs=2, minibatch_size=2))
    assert len(calls) == steps


def test_seat_gae_lambda_is_1_for_reinforce_and_the_configured_one_otherwise():
    import numpy as np

    seats = np.array([0, 1, 0])
    a, b = PPOParams(algo="a2c", gae_lambda=0.9), PPOParams(algo="a2c", gae_lambda=0.8)
    assert seat_gae_lambda([a, a], seats) == 0.9
    assert seat_gae_lambda([a, b], seats).tolist() == pytest.approx([0.9, 0.8, 0.9])
    r = [PPOParams(algo="reinforce", gae_lambda=x) for x in (0.9, 0.8)]
    assert seat_gae_lambda(r, seats) == 1.0


def test_policy_loss_branches_and_agree_at_the_old_policy():
    """At ratio 1 the clipped surrogate and the vanilla loss have the same gradient."""
    old, adv = torch.tensor([-0.5, -1.0, -2.0]), torch.tensor([1.0, -2.0, 0.5])
    grads = {}
    for algo in ("ppo", "a2c", "reinforce"):
        new = old.clone().requires_grad_()
        policy_loss(algo, new, old, adv, 0.2).backward()
        grads[algo] = new.grad.tolist()
    assert grads["ppo"] == pytest.approx(grads["a2c"]) and grads["a2c"] == grads["reinforce"]
    assert policy_loss("a2c", old, old, adv).item() == pytest.approx(-(old * adv).mean().item())
    with pytest.raises(ValueError, match="sarsa"):
        policy_loss("sarsa", old, old, adv)
    with pytest.raises(AssertionError):
        pg_loss(torch.zeros(4), torch.zeros(4, 1))


@pytest.mark.parametrize("algo", ["reinforce", "a2c"])
def test_training_records_the_algo_in_the_checkpoint_and_optuna(tmp_path, algo):
    from agents.ppo import load_checkpoint, load_runs, train

    cfg = ExperimentConfig.from_flat(
        algo=algo, n_envs=2, n_steps=16, n_updates=2, hidden=(16,), async_envs=False, eval_every=0,
        checkpoint_every=0, runs_dir=str(tmp_path), max_rounds=3)
    result = train(cfg, "pg", log_fn=None)
    _, saved, _ = load_checkpoint(result.run_dir / "checkpoints" / "latest.pt")
    assert saved.ppo.algo == algo
    assert load_runs(runs_dir=str(tmp_path))["user_attrs_cfg.algo"].tolist() == [algo]


# --- engine version stamp on checkpoints ------------------------------------------
def _checkpoint(tmp_path, **changes):
    """A small saved checkpoint, its engine keys edited (a value of None drops the key)."""
    from agents.ppo import save_checkpoint

    path = save_checkpoint(tmp_path / "c.pt", small_model(), None, ExperimentConfig.from_flat(hidden=(16,)), update=0)
    ckpt = torch.load(path, weights_only=False)
    for k, v in changes.items():
        if v is None:
            ckpt.pop(k, None)
        else:
            ckpt[k] = v
    torch.save(ckpt, path)
    return path


def test_checkpoint_carries_the_engine_stamp_and_warm_starts(tmp_path, recwarn):
    from agents.ppo import load_weights
    from sap.version import EngineVersionWarning, engine_stamp

    path = _checkpoint(tmp_path)
    ckpt = load_weights(path, [ActorCritic(N_STATES, N_ACTIONS, hidden=(16,))], device="cpu")
    assert {k: ckpt[k] for k in engine_stamp()} == engine_stamp()
    assert not [w for w in recwarn if issubclass(w.category, EngineVersionWarning)]


def test_checkpoint_from_another_engine_is_refused_unless_allowed(tmp_path):
    from agents.ppo import load_weights
    from sap.version import ENGINE_VERSION, EngineMismatchError, EngineVersionWarning

    path = _checkpoint(tmp_path, engine_version=ENGINE_VERSION + 1)
    model = ActorCritic(N_STATES, N_ACTIONS, hidden=(16,))
    with pytest.raises(EngineMismatchError):
        load_weights(path, [model], device="cpu")
    with pytest.warns(EngineVersionWarning):
        load_weights(path, [model], device="cpu", allow_engine_mismatch=True)


def test_checkpoint_without_an_engine_stamp_loads_with_a_warning(tmp_path):
    from agents.ppo import load_weights
    from sap.version import EngineVersionWarning

    path = _checkpoint(tmp_path, engine_version=None, engine_fingerprint=None)
    with pytest.warns(EngineVersionWarning, match="before engine versioning"):
        load_weights(path, [ActorCritic(N_STATES, N_ACTIONS, hidden=(16,))], device="cpu")


# --- engine checks in training (--resume, --init-from, --ghosts-from) --------------
def _tiny_cfg(tmp_path, **kw):
    base = dict(
        n_envs=2, n_steps=16, n_updates=1, minibatch_size=16, hidden=(16,), async_envs=False,
        eval_every=0, eval_episodes=2, checkpoint_every=0, runs_dir=str(tmp_path),
    )
    return ExperimentConfig.from_flat({**base, **kw})


def _tamper(path):
    """Mark a saved checkpoint or ghost pool as made by another engine."""
    import json

    if path.suffix == ".pt":
        ckpt = torch.load(path, weights_only=False)
        ckpt["engine_fingerprint"] = "000000000000"
        torch.save(ckpt, path)
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        header = {**json.loads(lines[0]), "engine_fingerprint": "000000000000"}
        path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n", encoding="utf-8")


def test_run_flag_sets_allow_engine_mismatch():
    from agents.ppo.cli.run import build_config, parse_args

    assert build_config(parse_args([])).run.allow_engine_mismatch is False
    assert build_config(parse_args(["--allow-engine-mismatch"])).run.allow_engine_mismatch is True


def test_resume_and_init_from_refuse_a_checkpoint_from_another_engine(tmp_path):

    from agents.ppo import train
    from sap.version import EngineMismatchError, EngineVersionWarning

    cfg = _tiny_cfg(tmp_path)
    run_dir = train(cfg, "old", log_fn=None).run_dir
    latest = run_dir / "checkpoints" / "latest.pt"
    _tamper(latest)
    with pytest.raises(EngineMismatchError):
        train(cfg.with_flat(n_updates=2), "old", log_fn=None, resume=True)
    with pytest.raises(EngineMismatchError):
        train(cfg.with_flat(init_from=str(latest)), "warm", log_fn=None)
    with pytest.warns(EngineVersionWarning):
        train(cfg.with_flat(n_updates=2, allow_engine_mismatch=True), "old", log_fn=None, resume=True)


def test_saved_and_imported_ghost_pools_are_checked(tmp_path):
    import random

    from agents.ppo.selfplay.pool import import_ghosts, make_pool
    from agents.ppo.train import _restore_pool
    from sap.ghosts import Ghost
    from sap.pets import make_pet
    from sap.team import Team
    from sap.version import EngineMismatchError, EngineVersionWarning

    src = make_pool(ExperimentConfig().selfplay)
    src.add([Ghost(Team("T", [make_pet("Ant")]), 2, 0)], random.Random(0))
    saved = src.save(tmp_path / "ghosts" / "latest.jsonl")
    _tamper(saved)
    cfg = _tiny_cfg(tmp_path, ghosts_from=(str(saved),))
    rng = random.Random(0)
    with pytest.raises(EngineMismatchError):
        _restore_pool(make_pool(cfg.selfplay), saved, cfg, rng, resumed=True)
    with pytest.raises(EngineMismatchError):
        _restore_pool(make_pool(cfg.selfplay), saved, cfg, rng, resumed=False)  # --ghosts-from
    with pytest.raises(EngineMismatchError):
        import_ghosts(make_pool(cfg.selfplay), [saved], rng)
    with pytest.warns(EngineVersionWarning):
        assert import_ghosts(make_pool(cfg.selfplay), [saved], rng, allow_engine_mismatch=True) == 1
    allowed = _tiny_cfg(tmp_path, ghosts_from=(str(saved),), allow_engine_mismatch=True)
    with pytest.warns(EngineVersionWarning):
        assert "restored 1" in _restore_pool(make_pool(allowed.selfplay), saved, allowed, rng, resumed=True)

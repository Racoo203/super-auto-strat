"""The entity network (agents/ppo/core/entity.py): encoder, pointer-style logits, and the rest of the pipeline."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.ppo import (  # noqa: E402
    ExperimentConfig, build_model, load_checkpoint, load_metrics, load_weights, save_checkpoint, train,
)
from agents.ppo.core.diagnostics import network_diagnostics, param_count  # noqa: E402
from agents.ppo.core.entity import N_TOKENS, SLOTS, TOKENS, EntityEncoder, PointerHead  # noqa: E402
from sap.env import ACTIONS, OBS_SIZE, SapEnv, observation_layout  # noqa: E402

N = len(ACTIONS)


def build(**kw):
    torch.manual_seed(0)
    return build_model(ExperimentConfig.from_flat(**{"arch": "entity", "hidden": (16, 16), **kw}), OBS_SIZE, N)


def game_states(n: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
    """(observations, masks) of a random player."""
    env, rng = SapEnv(), np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    out, masks = [], []
    while len(out) < n:
        out.append(obs)
        masks.append(info["action_mask"])
        obs, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(masks[-1]))))
        if terminated or truncated:
            obs, info = env.reset()
    return torch.as_tensor(np.stack(out)), torch.as_tensor(np.stack(masks))


def tokens_of(action: tuple) -> set[int]:
    """The tokens an action's logit is read from, spelled out by kind."""
    kind, a, b = action
    team, shop, item, pooled = (TOKENS[k].start for k in ("team", "shop_pets", "shop_items", "globals"))
    return {
        "buy_pet": lambda: {shop + a, pooled if b is None else team + b},
        "buy_item": lambda: {item + a, team + b},
        "sell": lambda: {team + a},
        "combine": lambda: {team + a, team + b},
        "move": lambda: {team + a, team + b},
        "freeze_pet": lambda: {shop + a},
        "freeze_item": lambda: {item + a},
        "reroll": lambda: {pooled},
        "end_turn": lambda: {pooled},
    }[kind]()


# --- encoder ---------------------------------------------------------------------------------------
def test_the_encoder_reads_one_token_per_slot_and_one_for_the_globals():
    enc = EntityEncoder(16, 2)
    obs, _ = game_states(4)
    assert N_TOKENS == 19 and enc(obs).shape == (4, 19, 16)
    # every observation value lands in exactly one block, in order
    blocks = torch.cat([enc.blocks(obs, name).flatten(1) for name in observation_layout()], dim=1)
    assert torch.equal(blocks, obs)
    assert {name: enc.blocks(obs, name).shape[1] for name in SLOTS} == SLOTS


def test_team_and_shop_pets_share_their_network_but_not_their_side():
    enc = EntityEncoder(16, 1)
    obs = torch.zeros(1, OBS_SIZE)
    enc.blocks(obs, "team")[0, 0] = enc.blocks(obs, "shop_pets")[0, 0] = torch.rand(enc.blocks(obs, "team").shape[-1])
    with torch.no_grad():
        enc.slot_embed.zero_()
        z = enc(obs)[0]
        assert not torch.allclose(z[TOKENS["team"]][0], z[TOKENS["shop_pets"]][0], atol=1e-3)
        enc.shop_embed.copy_(enc.team_embed)
        z = enc(obs)[0]
        assert torch.allclose(z[TOKENS["team"]][0], z[TOKENS["shop_pets"]][0], atol=1e-5)


@pytest.mark.parametrize("hidden,match", [
    ((16, 8), "once per transformer layer"), ((), "once per transformer layer"),
    ((2048, 1024, 512), "once per transformer layer"),  # run.arch=entity with the default run.hidden
    ((18, 18), "divisible"), ((2,), "divisible")])
def test_a_wrong_hidden_is_refused(hidden, match):
    with pytest.raises(ValueError, match=match):
        build(hidden=hidden)


def test_other_observations_or_actions_are_refused():
    cfg = ExperimentConfig.from_flat(arch="entity", hidden=(16, 16))
    for sizes in [(6, N), (OBS_SIZE, 4)]:
        with pytest.raises(ValueError, match="SapEnv"):
            build_model(cfg, *sizes)


# --- action logits ---------------------------------------------------------------------------------
def test_each_token_moves_exactly_the_logits_of_the_actions_that_name_it():
    torch.manual_seed(0)
    head = PointerHead(16)
    z = torch.randn(1, N_TOKENS, 16)
    before = head(z)
    assert before.shape == (1, N)
    for token in range(N_TOKENS):
        changed = z.clone()
        changed[0, token] += 5 * torch.randn(16)
        moved = (head(changed) != before)[0].nonzero().flatten().tolist()
        assert moved == [i for i, a in enumerate(ACTIONS) if token in tokens_of(a)], token


def test_pairs_are_ordered():
    torch.manual_seed(0)
    logits = PointerHead(16)(torch.randn(1, N_TOKENS, 16))[0]
    for kind in ("move", "combine"):
        assert logits[ACTIONS.index((kind, 0, 1))] != logits[ACTIONS.index((kind, 1, 0))]


def test_permuting_the_slots_permutes_their_actions():
    """Without slot embeddings the network can't tell slots apart: shuffling the pets and items in the
    observation shuffles the logits of the actions that name them, and nothing else."""
    model = build()
    with torch.no_grad():
        model.trunk.slot_embed.zero_()
    obs, _ = game_states()
    obs = obs + 0.1 * torch.rand_like(obs)  # every slot different, also the empty ones
    rng = random.Random(1)
    order = {name: rng.sample(range(n), n) for name, n in SLOTS.items()}  # new slot i holds old slot order[i]
    shuffled = obs.clone()
    for name, perm in order.items():
        model.trunk.blocks(shuffled, name)[:] = model.trunk.blocks(obs, name)[:, perm]

    def old(action: tuple) -> tuple:
        kind, a, b = action
        block_a = {"buy_pet": "shop_pets", "freeze_pet": "shop_pets", "buy_item": "shop_items",
                   "freeze_item": "shop_items"}.get(kind, "team")
        return kind, None if a is None else order[block_a][a], None if b is None else order["team"][b]

    with torch.no_grad():
        logits, value = model(obs)
        got, got_value = model(shuffled)
    source = [ACTIONS.index(old(a)) for a in ACTIONS]
    assert source != list(range(N)) and logits.std(dim=1).min() > 1e-3
    assert torch.allclose(got, logits[:, source], atol=1e-5)
    assert torch.allclose(got_value, value, atol=1e-5)
    # with the slot embeddings back, position matters
    with torch.no_grad():
        model.trunk.slot_embed.normal_()
        assert not torch.allclose(model(shuffled)[0], model(obs)[0][:, source], atol=1e-4)


def test_shapes_mask_and_a_near_uniform_start():
    model = build()
    obs, mask = game_states()
    logits, value = model(obs)
    assert logits.shape == (len(obs), N) and value.shape == (len(obs),)
    for _ in range(5):
        action, log_prob, _ = model.act(obs, mask)
        assert mask[torch.arange(len(obs)), action].all()
    dist, _ = model.distribution(obs, mask)
    assert torch.allclose(dist.entropy(), mask.sum(1).float().log(), atol=1e-3)
    assert torch.allclose(dist.log_prob(action), log_prob, atol=1e-6)


def test_train_and_eval_mode_compute_the_same():
    model = build()
    obs, _ = game_states()
    logits, value = model.train()(obs)
    with torch.no_grad():
        again = model.eval()(obs)
    assert torch.allclose(again[0], logits, atol=1e-6) and torch.allclose(again[1], value, atol=1e-6)


# --- the rest of the pipeline ----------------------------------------------------------------------
@pytest.mark.parametrize("shared", [True, False])
def test_the_value_loss_reaches_the_policy_encoder_only_when_shared(shared):
    model = build(shared_trunk=shared)
    model(game_states(5)[0])[1].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.trunk.parameters()) == shared
    assert (model.value_trunk is None) == shared


def test_diagnostics_measure_every_layer_and_the_entity_embeddings():
    obs, _ = game_states()
    d = network_diagnostics(build(), obs)
    # pet, item and globals MLPs, 2 transformer layers, 5 kinds of pairs
    assert {k for k in d if "/dormant/" in k} == {f"diag/dormant/l{i}" for i in range(10)}
    assert 1 < d["diag/srank"] <= 16 and d["diag/srank_frac"] == d["diag/srank"] / 16
    assert "diag/srank_value" not in d

    model = build(shared_trunk=False)
    with torch.no_grad():  # kill 4 of the 64 units of the first transformer layer
        model.trunk.layers[0].up.weight[:4] = 0
        model.trunk.layers[0].up.bias[:4] = -1
    dead = network_diagnostics(model, obs)
    assert dead["diag/dormant/l3"] >= 4 / 64
    assert {f"diag/dormant/v{i}" for i in range(5)} | {"diag/srank_value"} <= set(dead)

    with torch.no_grad():  # every entity the same embedding: one direction
        model.trunk.norm.weight.zero_()
        model.trunk.norm.bias.fill_(1.0)
    assert network_diagnostics(model, obs)["diag/srank"] == 1


def test_checkpoints_round_trip_and_only_fit_the_same_network(tmp_path):
    from agents.ppo.cli.run import build_config, parse_args

    model, (obs, _) = build(), game_states()
    cfg = ExperimentConfig.from_flat(arch="entity", hidden=(16, 16))
    path = save_checkpoint(tmp_path / "c.pt", model, None, cfg, update=0)
    loaded = load_checkpoint(path, device="cpu")[0]
    assert all(torch.equal(a, b) for a, b in zip(model(obs), loaded(obs)))
    assert param_count(loaded) == param_count(model)
    got = build_config(parse_args([f"run.init_from={path.as_posix()}"]))
    assert got.run.arch == "entity" and got.run.hidden == (16, 16)
    with pytest.raises(ValueError, match="arch"):
        load_weights(path, [build(arch="mlp")], device="cpu")


def tiny_cfg(tmp_path, **kw):
    return ExperimentConfig.from_flat({**dict(
        arch="entity", n_envs=2, n_steps=16, n_updates=2, minibatch_size=16, hidden=(16, 16), async_envs=False,
        eval_every=2, eval_episodes=1, checkpoint_every=0, runs_dir=str(tmp_path)), **kw})


def test_entity_trains_resumes_and_is_distilled_into(tmp_path):
    from agents.ppo.analysis.distill import distill

    first = train(tiny_cfg(tmp_path), "e", log_fn=None)
    second = train(tiny_cfg(tmp_path, n_updates=3), "e", log_fn=None, resume=True)
    m = load_metrics(second.run_dir)
    assert len(m) == 3 and m["diag/srank"].notna().any() and m["loss/entropy"].notna().all()
    assert not torch.equal(first.model.trunk.slot_embed, second.model.trunk.slot_embed)  # it learns
    teacher = train(tiny_cfg(tmp_path, arch="mlp", n_updates=1), "teacher", log_fn=None)
    student = distill(teacher.run_dir / "checkpoints" / "latest.pt", tiny_cfg(tmp_path, eval_episodes=0),
                      "student", iters=2, log_fn=None)
    assert isinstance(student.model.policy_head, PointerHead)


def test_pbt_copies_the_whole_network():
    from agents.ppo.selfplay import pbt

    cfg = ExperimentConfig.from_flat(arch="entity", hidden=(16, 16), pbt_enabled=True, pbt_population=2, n_envs=2)
    models = [build(), build()]
    with torch.no_grad():
        models[1].trunk.slot_embed.add_(1)
    opts = [torch.optim.Adam(m.parameters()) for m in models]
    obs, _ = game_states(5)
    for m, opt in zip(models, opts):
        m(obs)[0].sum().backward()
        opt.step()
    members = pbt.init_members(cfg)
    pbt.exploit(members[0], members[1], models, opts, 1, cfg.pbt, random.Random(0))
    assert all(torch.equal(a, b) for a, b in zip(models[0](obs), models[1](obs)))

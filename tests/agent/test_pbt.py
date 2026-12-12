"""Population-based training: per-policy hyperparameters, the exploit/explore step, fitness, and
PBT runs of train() with resume (agents/ppo/selfplay/pbt.py, agents/ppo/train.py)."""

import dataclasses
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.ppo.config import ExperimentConfig, PPOParams, SelfPlayConfig  # noqa: E402
from agents.ppo.core.advantages import compute_gae  # noqa: E402
from agents.ppo.core.network import ActorCritic  # noqa: E402
from agents.ppo.selfplay import pbt as pbt_mod  # noqa: E402
from agents.ppo.selfplay.pbt import Member  # noqa: E402
from agents.ppo.selfplay.pool import push_opponents  # noqa: E402
from agents.ppo.train import seat_gae_lambda  # noqa: E402
from sap.ghosts import IMPORTED_SOURCE, GhostPool  # noqa: E402


class FakeEnvs:
    def __init__(self):
        self.attrs = {}

    def set_attr(self, name, values):
        self.attrs[name] = values


# --- per-policy hyperparameters -------------------------------------------------------
def test_vector_gae_lambda_matches_a_scalar_run_per_column():
    g = torch.Generator().manual_seed(0)
    T, N = 6, 4
    rewards, values = torch.randn(T, N, generator=g), torch.randn(T, N, generator=g)
    dones = (torch.rand(T, N, generator=g) < 0.2).float()
    last = torch.randn(N, generator=g)
    lams = [0.9, 0.95, 0.8, 0.99]
    adv, ret = compute_gae(rewards, values, dones, last, 0.99, torch.tensor(lams))
    for j, lam in enumerate(lams):
        a, r = compute_gae(rewards, values, dones, last, 0.99, lam)
        torch.testing.assert_close(adv[:, j], a[:, j])
        torch.testing.assert_close(ret[:, j], r[:, j])


def test_seat_gae_lambda_is_a_float_when_shared_else_one_per_seat():
    seat = np.array([0, 1, 0, 1])
    same = [PPOParams(), PPOParams()]
    assert seat_gae_lambda(same, seat) == PPOParams().gae_lambda
    mixed = [PPOParams(gae_lambda=0.9), PPOParams(gae_lambda=0.8)]
    assert seat_gae_lambda(mixed, seat).tolist() == pytest.approx([0.9, 0.8, 0.9, 0.8])


def test_push_opponents_per_policy_overrides_reach_each_seat():
    envs, seat = FakeEnvs(), np.array([0, 1, 2, 0, 1, 2])
    sp = SelfPlayConfig(n_policies=3, ghost_history_prob=0.2)
    push_opponents(envs, seat, GhostPool(), sp, per_policy={1: {"history_prob": 0.5}, 2: {"sources": {0}}})
    fns = envs.attrs["opponent_fn"]
    assert [f.history_prob for f in fns] == [0.2, 0.5, 0.2, 0.2, 0.5, 0.2]
    assert fns[0].sources == {1, 2, IMPORTED_SOURCE} and fns[2].sources == {0}
    push_opponents(envs, seat, GhostPool(), sp)  # no overrides: today's behaviour
    assert all(f.history_prob == 0.2 for f in envs.attrs["opponent_fn"])


def test_ppo_params_replace_keeps_the_rest():  # how members build their PPOParams
    p = dataclasses.replace(PPOParams(), lr=1e-3, clip_eps=0.1)
    assert (p.lr, p.clip_eps, p.n_epochs) == (1e-3, 0.1, PPOParams().n_epochs)
    assert ExperimentConfig().ppo == PPOParams()


# --- members: init, perturb, truncation, exploit ----------------------------------------
def pbt_cfg(**kw):
    return ExperimentConfig.from_flat({"pbt_enabled": True, "n_envs": 4, **kw})


def tiny_members(cfg, n_states=6, n_actions=3):
    torch.manual_seed(0)
    members = pbt_mod.init_members(cfg)
    models = [ActorCritic(n_states, n_actions, hidden=(8,)) for _ in members]
    opts = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in models]
    for m, opt in zip(members, opts):
        pbt_mod.apply_genes(m, opt)
    for model, opt in zip(models, opts):  # give each optimizer some state
        loss = model(torch.randn(4, n_states))[1].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return members, models, opts


def test_validate_refuses_bad_configs():
    pbt_mod.validate(pbt_cfg())
    pbt_mod.validate(pbt_cfg(n_policies=4))
    for bad in (dict(opponent="random"), dict(n_policies=3), dict(pbt_population=1), dict(pbt_truncation=0.6),
                dict(pbt_genes=("gamma",)), dict(pbt_perturb_factors=(0.0, 1.2)), dict(pbt_interval=0),
                dict(n_envs=3)):
        with pytest.raises(ValueError):
            pbt_mod.validate(pbt_cfg(**bad))


def test_validate_refuses_genes_the_algo_ignores():
    with pytest.raises(ValueError, match="clip_eps.*no effect"):
        pbt_mod.validate(pbt_cfg(algo="a2c"))
    pbt_mod.validate(pbt_cfg(algo="a2c", pbt_genes=("lr", "gae_lambda")))
    with pytest.raises(ValueError, match="gae_lambda.*no effect"):
        pbt_mod.validate(pbt_cfg(algo="reinforce", pbt_genes=("lr", "gae_lambda")))
    pbt_mod.validate(pbt_cfg(algo="reinforce", pbt_genes=("lr", "entropy_coef")))


def test_init_members_starts_member_0_at_the_config_and_perturbs_the_rest():
    cfg = pbt_cfg(pbt_exploiter=True)
    members = pbt_mod.init_members(cfg)
    assert len(members) == 5 and [m.exploiter for m in members] == [False] * 4 + [True]
    assert members[0].genes == pbt_mod.config_genes(cfg)
    assert members[0].genes["lr"] == cfg.ppo.lr and members[0].genes["ghost_history_prob"] == 0.2
    assert all(m.lineage[0]["event"] == "init" and m.parent == -1 for m in members)
    assert pbt_mod.init_members(cfg) == members  # seeded


def test_perturb_uses_only_the_factors_and_stays_in_bounds():
    pbt = pbt_cfg().pbt
    rng = random.Random(0)
    genes = {"lr": 1e-4, "clip_eps": 0.39, "gae_lambda": 0.81}
    for _ in range(50):
        out = pbt_mod.perturb(genes, pbt, rng)
        for g, v in out.items():
            lo, hi = pbt.bounds[g]
            assert lo <= v <= hi
            assert v in (pytest.approx(genes[g] * 0.8), pytest.approx(genes[g] * 1.2), lo, hi)


def test_truncation_picks_the_bottom_and_top_quarter_with_at_least_one():
    assert pbt_mod.truncation({0: 0.5, 1: 0.1, 2: 0.9, 3: 0.3}, 0.25) == ([1], [2])
    assert pbt_mod.truncation({i: float(i) for i in range(8)}, 0.25) == ([0, 1], [7, 6])
    assert pbt_mod.truncation({0: 0.2, 1: 0.2}, 0.25) == ([1], [0])  # ties: lower id ranks higher
    assert pbt_mod.truncation({0: float("nan"), 1: 0.0, 2: 1.0}, 0.25) == ([0], [2])


def test_exploit_copies_weights_optimizer_and_genes_then_perturbs():
    cfg = pbt_cfg()
    members, models, opts = tiny_members(cfg)
    src, dst = members[2], members[1]
    donor_state = {k: v.clone() for k, v in models[2].state_dict().items()}
    donor_genes = dict(src.genes)
    ev = pbt_mod.exploit(dst, src, models, opts, 7, cfg.pbt, random.Random(1))
    for k, v in models[1].state_dict().items():
        torch.testing.assert_close(v, donor_state[k])
    s1, s2 = opts[1].state_dict()["state"][0], opts[2].state_dict()["state"][0]
    assert s1["step"] == s2["step"]
    torch.testing.assert_close(s1["exp_avg"], s2["exp_avg"])
    assert opts[1].param_groups[0]["lr"] == dst.genes["lr"]
    assert opts[2].param_groups[0]["lr"] == src.genes["lr"]
    assert ev["from"] == 2 and ev["member"] == 1 and ev["genes"] == dst.genes
    assert dst.lineage[:-1] == src.lineage and dst.lineage[-1]["event"] == "exploit" and dst.parent == 2
    assert src.genes == donor_genes  # donor untouched
    models[1].trunk[0].weight.data += 1  # a copy, not shared tensors
    for k, v in models[2].state_dict().items():
        torch.testing.assert_close(v, donor_state[k])


def test_pbt_step_replaces_the_worst_and_never_truncates_the_exploiter():
    cfg = pbt_cfg(pbt_exploiter=True)
    members, models, opts = tiny_members(cfg)
    fitness = {0: 0.9, 1: 0.1, 2: 0.5, 3: 0.4, 4: -5.0}  # the exploiter scores lowest
    events = pbt_mod.pbt_step(members, fitness, models, opts, 49, cfg)
    assert [(e["event"], e["member"], e["from"]) for e in events] == [("exploit", 1, 0)]
    assert members[4].fitness == -5.0 and members[4].parent == -1
    events = pbt_mod.pbt_step(members, {**fitness, 4: -6.0}, models, opts, 99, cfg)  # exploiter got worse
    assert ("explore", 4) in [(e["event"], e["member"]) for e in events]
    assert members[4].lineage[-1]["event"] == "explore"


# --- fitness -------------------------------------------------------------------------------
def test_combine_fitness_adds_the_scaled_trueskill_to_the_benchmark():
    assert pbt_mod.combine_fitness(0.4, 10.0, 1.0) == pytest.approx(0.4 + 10 / pbt_mod.TS_SCALE)
    assert pbt_mod.combine_fitness(0.4, 10.0, 0.0) == 0.4
    assert pbt_mod.combine_fitness(None, 10.0, 2.0) == pytest.approx(20 / pbt_mod.TS_SCALE)  # no benchmark


def test_population_fitness_scores_mains_and_the_exploiter_vs_the_leader():
    from agents.ppo.evaluation.evaluate import h2h_ghosts

    cfg = pbt_cfg(pbt_exploiter=True, pbt_population=3, pbt_h2h_episodes=2, pbt_bench_episodes=2)
    env_kwargs = {"max_rounds": 3}
    from sap.env import SapEnv

    env = SapEnv()
    n_states, n_actions = env.observation_space.shape[0], int(env.action_space.n)
    members, models, _ = tiny_members(cfg, n_states, n_actions)
    bench = h2h_ghosts(models[0], 2, seed=99, env_kwargs=env_kwargs)
    out = pbt_mod.population_fitness(models, members, cfg, bench, env_kwargs)
    assert set(out["fitness"]) == {0, 1, 2, 3} and out["leader"] in (0, 1, 2)
    for i in (0, 1, 2):
        p = out["parts"][i]
        assert 0 <= p["bench_win_rate"] <= 1 and p["ts_sigma"] < 25 / 3  # every main member was rated
        assert p["fitness"] == pytest.approx(pbt_mod.combine_fitness(p["bench_win_rate"], p["ts_conservative"], 1.0))
    assert out["fitness"][out["leader"]] == max(out["fitness"][i] for i in (0, 1, 2))
    assert out["parts"][3]["fitness"] == out["parts"][3]["vs_leader_win_rate"]
    no_bench = pbt_mod.population_fitness(models, members, cfg, None, env_kwargs)
    assert no_bench["parts"][0]["bench_win_rate"] is None


# --- train() with PBT -------------------------------------------------------------------
def _pbt_run_cfg(tmp_path, **kw):
    base = dict(
        n_envs=3, n_steps=16, n_updates=2, minibatch_size=16, hidden=(16,), async_envs=False, eval_every=0,
        checkpoint_every=0, runs_dir=str(tmp_path), max_rounds=3, pbt_enabled=True, pbt_population=2,
        pbt_exploiter=True, pbt_interval=1, pbt_h2h_episodes=2, pbt_bench_episodes=2,
    )
    return ExperimentConfig.from_flat({**base, **kw})


def _rows(path):
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.filterwarnings("ignore:no benchmark set")
def test_pbt_run_logs_each_step_and_resume_restores_every_member(tmp_path):
    from agents.ppo import train

    cfg = _pbt_run_cfg(tmp_path)
    result = train(cfg, "pbt", log_fn=None)
    assert len(result.models) == 3  # two members + the exploiter
    rows = _rows(result.run_dir / "pbt.jsonl")
    assert [r["update"] for r in rows] == [0, 1]
    assert all(r["leader"] in (0, 1) and len(r["members"]) == 3 for r in rows)
    assert rows[-1]["members"][2]["exploiter"] and "vs_leader_win_rate" in rows[-1]["fitness"]["2"]
    metrics = _rows(result.run_dir / "metrics.jsonl")
    assert {"pbt/leader", "pbt/exploits", "pbt/p0/fitness", "pbt/p0/lr", "pbt/p1/ts_conservative",
            "pbt/p2/vs_leader_win_rate", "pbt/p1/parent"} <= set(metrics[-1])

    ckpts = [torch.load(result.run_dir / "checkpoints" / name, weights_only=False)
             for name in ("latest.pt", "latest_p1.pt", "latest_p2.pt")]
    saved = rows[-1]["members"]
    for p, ckpt in enumerate(ckpts):
        assert ckpt["pbt"] == saved[p] and ckpt["pbt_leader"] == rows[-1]["leader"]
        assert ckpt["optimizer"]["param_groups"][0]["lr"] == saved[p]["genes"]["lr"]

    train(cfg.with_flat(n_updates=3), "pbt", log_fn=None, resume=True)
    rows = _rows(result.run_dir / "pbt.jsonl")
    assert [r["update"] for r in rows] == [0, 1, 2]
    events = rows[-1]["events"]
    for p, m in enumerate(rows[-1]["members"]):
        mine = [e for e in events if e["member"] == p]
        if not mine:  # untouched by the step: exactly what was saved
            assert m["genes"] == saved[p]["genes"] and m["lineage"] == saved[p]["lineage"]
        elif mine[-1]["event"] == "exploit":  # took the donor's saved lineage
            assert m["lineage"][:-1] == saved[mine[-1]["from"]]["lineage"]
        else:  # the exploiter re-perturbed its own genes
            assert m["lineage"][:-1] == saved[p]["lineage"]


def test_pbt_refuses_a_config_it_cannot_run(tmp_path):
    from agents.ppo import train

    with pytest.raises(ValueError, match="n_policies"):
        train(_pbt_run_cfg(tmp_path, n_policies=2), "bad", log_fn=None)
    assert not (tmp_path / "bad").exists()  # refused before the run dir opens


def test_pbt_4_config_loads_and_validates():
    from pathlib import Path

    from agents.ppo.config import load_config

    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "configs" / "pbt" / "pbt-4.yaml")
    assert cfg.pbt.enabled and cfg.pbt.population == 4 and pbt_mod.n_members(cfg.pbt) == 4
    assert cfg.eval.benchmark  # from base.yaml: fitness needs it
    pbt_mod.validate(cfg)
    with_exploiter = load_config(root / "configs" / "pbt" / "pbt-4.yaml", ["pbt.exploiter=true"])
    pbt_mod.validate(with_exploiter)
    assert pbt_mod.n_members(with_exploiter.pbt) == 5 <= with_exploiter.run.n_envs


def test_member_round_trips_through_a_dict():
    m = pbt_mod.init_members(pbt_cfg())[1]
    m.fitness = 0.3
    assert Member.from_dict(m.to_dict()) == m
    assert m.ppo_params(PPOParams()).lr == m.genes["lr"]

"""Population-based training: per-policy hyperparameters, the exploit/explore step, fitness, and
PBT runs of train() with resume (agents/ppo/selfplay/pbt.py, agents/ppo/train.py)."""

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.ppo.config import ExperimentConfig, PPOParams, SelfPlayConfig  # noqa: E402
from agents.ppo.core.advantages import compute_gae  # noqa: E402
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

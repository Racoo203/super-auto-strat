"""Generalized Advantage Estimation, as a pure function of the rollout tensors."""

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float | torch.Tensor,
    gae_lambda: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(gamma, lambda). Returns (advantages, returns), both shaped like `rewards`.

    rewards, values, dones: (T, N), laid out as in buffer.py (row t: r_t, V(s_t), done_t).
    last_value: V(s_T), shape (N,), the value of the obs *after* the last stored step, used to
    bootstrap the final row (episodes are usually cut mid-way by T).
    gamma: a float (the same discount on every step), or a (T, N) tensor gamma_t of per-step
    discounts. With gamma_mode="round" (buffer.py) gamma_t is gamma on the steps that ended a round
    and 1.0 on shop actions, so the return is discounted once per round, not once per action.

    Loop backwards over t = T-1 ... 0:
        next_value  = last_value if t == T-1 else values[t+1]
        nonterminal = 1 - dones[t]
        delta_t = r_t + gamma_t * nonterminal * next_value - V(s_t)
        A_t     = delta_t + gamma_t * lambda * nonterminal * A_{t+1}      (A_T = 0)
    then returns = advantages + values (the value-function targets). lambda stays per step.

    Note: this treats truncation (max_rounds hit) like termination. Strictly you'd bootstrap
    V(final_obs) on truncation; with max_rounds=40 it's rare, so it's fine to start with.

    tests/agent/test_ppo.py::test_compute_gae* check hand-computed cases.
    """
    T, N = rewards.shape
    gammas = torch.as_tensor(gamma, dtype=rewards.dtype, device=rewards.device).expand(T, N)
    advantages = torch.zeros_like(rewards)
    A_t = 0
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        nonterminal = 1 - dones[t]
        delta_t = rewards[t] + gammas[t] * nonterminal * next_value - values[t]
        A_t = delta_t + gae_lambda * gammas[t] * nonterminal * A_t
        advantages[t] = A_t

    returns = values + advantages
    return advantages, returns

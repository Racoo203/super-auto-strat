"""Epsilon-greedy acting over the legal actions."""

import torch


@torch.no_grad()
def epsilon_greedy(model, obs: torch.Tensor, mask: torch.Tensor, epsilon: float) -> torch.Tensor:
    """(B,) actions: per env, with probability epsilon a uniformly random legal action, else the legal one
    with the highest Q-value. Draws from torch's global generator (seeded by run.seed)."""
    greedy = model.q_values(obs, mask).argmax(-1)
    if epsilon <= 0:
        return greedy
    random_legal = torch.multinomial(mask.float(), 1).squeeze(-1)
    explore = torch.rand(len(obs), device=obs.device) < epsilon
    return torch.where(explore, random_legal, greedy)

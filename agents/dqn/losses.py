"""The masked double-DQN target and one gradient step on it."""

import torch
from torch import nn
from torch.nn import functional as F

from ..ppo.core.network import MASKED_LOGIT
from .replay import Batch


def double_q_target(returns: torch.Tensor, discounts: torch.Tensor, next_masks: torch.Tensor,
                    q_online: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
    """R + discount * Q_target(s', a*) with a* = argmax of Q_online(s', a) over the LEGAL next actions.

    returns, discounts (B,); next_masks, q_online, q_target (B, n_actions), the Q-values being the two
    networks' at s' = s_{t+n}. The online network picks the action and the target network values it
    (double DQN, van Hasselt et al. 2016), which damps the overestimation a plain max brings. The mask is
    applied here even though q_values() already masks, so the target never depends on the caller for it."""
    best = torch.where(next_masks, q_online, torch.full_like(q_online, MASKED_LOGIT)).argmax(-1, keepdim=True)
    value = q_target.gather(-1, best).squeeze(-1)
    # where, not a plain product: in a window that ended its game, s' belongs to another game
    return returns + torch.where(discounts > 0, discounts * value, torch.zeros_like(value))


def dqn_step(model, target, optimizer, batch: Batch, max_grad_norm: float) -> dict[str, float]:
    """One optimizer step on a replay batch: Huber loss (linear past an error of 1) between Q(s_t, a_t) and the
    target. Returns its diagnostics, measured before the step."""
    with torch.no_grad():
        y = double_q_target(batch.returns, batch.discounts, batch.next_masks,
                            model.q_values(batch.next_obs, batch.next_masks),
                            target.q_values(batch.next_obs, batch.next_masks))
    q = model.q_values(batch.obs, batch.masks).gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
    loss = F.smooth_l1_loss(q, y)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite DQN loss ({loss.item()}) -- training diverged, stopping before it "
                                 "corrupts the model further")
    optimizer.zero_grad()
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return {"dqn/loss": loss.item(), "dqn/td_error": (q.detach() - y).abs().mean().item(),
            "dqn/q": q.detach().mean().item(), "dqn/target": y.mean().item(), "diag/grad_norm": grad_norm.item()}

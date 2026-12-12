"""Actor-critic network: one shared trunk, a policy head (logits) and a value head V(s).
With run.shared_trunk=false the value head gets its own trunk instead.

Why logits instead of a final Softmax:
  * Illegal actions are masked by setting their logit to a huge negative number *before* the
    softmax. The softmax then gives them probability ~0 and the legal ones already sum to 1,
    so there's no "multiply by mask and renormalise" step (that's what the old `select_act` did,
    because masking *after* a softmax breaks the sum-to-1 property).
  * PPO needs log pi(a|s). `Categorical(logits=...)` computes it with log-softmax, which is
    numerically stable; `log(softmax(x))` can underflow to log(0) = -inf.
  * The same masked distribution is rebuilt during the update, so the new log-probs are
    comparable with the old ones stored in the buffer.
"""

import torch
from torch import nn
from torch.distributions import Categorical

MASKED_LOGIT = -1e9  # not -inf: -inf gives 0 * -inf = NaN in the entropy


class ActorCritic(nn.Module):
    """shared_trunk=False gives the value head a trunk of its own (value_trunk, same sizes), so the
    value loss no longer shapes the policy's features, for about twice the parameters."""

    def __init__(self, n_states: int, n_actions: int, hidden: tuple[int, ...] = (2048, 1024, 512),
                 shared_trunk: bool = True):
        super().__init__()
        self.n_states, self.n_actions = n_states, n_actions
        self.trunk, last = self.make_trunk(n_states, hidden)
        self.policy_head = nn.Linear(last, n_actions)  # pi(.|s) as logits
        self.value_head = nn.Linear(last, 1)           # V(s): one number per state
        self.value_trunk = None if shared_trunk else self.make_trunk(n_states, hidden)[0]

    def make_trunk(self, n_states: int, hidden: tuple[int, ...]) -> tuple[nn.Module, int]:
        """(module, output width). Subclasses override this to change the architecture."""
        layers, last = [], n_states
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        return nn.Sequential(*layers), last

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs: (B, n_states) -> logits (B, n_actions), value (B,)."""
        z = self.trunk(obs)
        z_value = z if self.value_trunk is None else self.value_trunk(obs)
        return self.policy_head(z), self.value_head(z_value).squeeze(-1)

    def distribution(
        self, obs: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[Categorical, torch.Tensor]:
        """Masked action distribution and V(s). Used both when acting and when updating."""
        logits, value = self(obs)
        logits = torch.where(action_mask, logits, torch.full_like(logits, MASKED_LOGIT))
        return Categorical(logits=logits), value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, action_mask: torch.Tensor):
        """Sample actions for a batch of envs. Returns (action, log_prob, value), each (B,).

        This replaces the old `select_act`. No gradients: these are the "old policy" numbers
        that get stored in the rollout buffer.
        """
        dist, value = self.distribution(obs, action_mask)
        action = dist.sample()
        return action, dist.log_prob(action), value


# Architectures by RunConfig.arch. A new one only needs a constructor
# `(n_states, n_actions, run_cfg) -> nn.Module` exposing forward(obs) -> (logits, value),
# distribution(obs, mask) and act(obs, mask) like ActorCritic (subclassing it is the easy way).
ARCHS = {
    "mlp": lambda n_states, n_actions, cfg: ActorCritic(
        n_states, n_actions, hidden=tuple(cfg.hidden), shared_trunk=getattr(cfg, "shared_trunk", True)),
}


def build_model(cfg, n_states: int, n_actions: int) -> nn.Module:
    """The network `cfg.run.arch` names (default "mlp" = ActorCritic with `cfg.run.hidden`).
    cfg: an ExperimentConfig, or its RunConfig (anything with arch and hidden; shared_trunk is optional)."""
    cfg = getattr(cfg, "run", cfg)
    arch = getattr(cfg, "arch", "mlp") or "mlp"
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; known: {sorted(ARCHS)}")
    return ARCHS[arch](n_states, n_actions, cfg)

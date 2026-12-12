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

from .entity import POOLED, TOKENS, make_encoder, make_pointer_head, value_layer

MASKED_LOGIT = -1e9  # not -inf: -inf gives 0 * -inf = NaN in the entropy


class ActorCritic(nn.Module):
    """shared_trunk=False gives the value head a trunk of its own (value_trunk, same sizes), so the
    value loss no longer shapes the policy's features, for about twice the parameters."""

    def __init__(self, n_states: int, n_actions: int, hidden: tuple[int, ...] = (2048, 1024, 512),
                 shared_trunk: bool = True):
        super().__init__()
        self.n_states, self.n_actions = n_states, n_actions
        self.trunk, last = self.make_trunk(n_states, hidden)
        self.policy_head, self.value_head = self.make_heads(last, n_actions)
        self.value_trunk = None if shared_trunk else self.make_trunk(n_states, hidden)[0]

    def make_trunk(self, n_states: int, hidden: tuple[int, ...]) -> tuple[nn.Module, int]:
        """(module, output width). Subclasses override this to change the architecture."""
        layers, last = [], n_states
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        return nn.Sequential(*layers), last

    def make_heads(self, last: int, n_actions: int) -> tuple[nn.Module, nn.Module]:
        """pi(.|s) as logits, and V(s): one number per state."""
        return nn.Linear(last, n_actions), nn.Linear(last, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs: (B, n_states) -> logits (B, n_actions), value (B,)."""
        z = self.trunk(obs)
        z_value = z if self.value_trunk is None else self.value_trunk(obs)
        return self.policy_head(z), self.value_head(z_value).squeeze(-1)

    def observe(self, obs: torch.Tensor) -> None:
        """Take in a batch of training observations (..., n_states) for running statistics. Called
        after each PPO update. Nothing to do here; SimbaActorCritic updates its observation norm."""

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


class RunningNorm(nn.Module):
    """Normalise each feature by its running mean and variance, clipped to +-clip (rare one-hot
    features have almost no variance). The statistics are buffers, so checkpoints, resumes and PBT
    copies carry them. They change only in update(), never in forward(): PPO compares log-probs from
    the rollout with new ones on the same states, which must see the same inputs."""

    def __init__(self, n_features: int, eps: float = 1e-5, clip: float = 10.0):
        super().__init__()
        self.eps, self.clip = eps, clip
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("var", torch.ones(n_features))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Merge a batch (..., n_features) into the statistics (Chan et al.'s parallel variance)."""
        x = x.reshape(-1, x.shape[-1])
        n, old = len(x), int(self.count)
        if n == 0:
            return
        w = n / (old + n)  # the batch's weight; 1 for the first batch, which replaces the (0, 1) start
        mean, var = x.mean(0), x.var(0, correction=0)
        delta = mean - self.mean
        self.var.copy_((1 - w) * self.var + w * var + w * (1 - w) * delta**2)
        self.mean.add_(w * delta)
        self.count.add_(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


class SimbaBlock(nn.Module):
    """x + MLP(LayerNorm(x)), the MLP widening 4x and back. The identity path keeps a linear route
    from the input to the heads: the "simplicity bias" that lets SimBa grow without overfitting."""

    def __init__(self, width: int, expansion: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, expansion * width)
        self.act = nn.ReLU()
        self.down = nn.Linear(expansion * width, width)
        for layer in (self.up, self.down):
            nn.init.kaiming_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(self.act(self.up(self.norm(x))))


class SimbaActorCritic(ActorCritic):
    """SimBa (Lee et al., ICLR 2025): running observation norm -> linear -> residual blocks -> LayerNorm.
    hidden has one entry per block, all equal to the width: (256, 256) is width 256 with 2 blocks."""

    def __init__(self, n_states: int, n_actions: int, hidden: tuple[int, ...] = (256, 256),
                 shared_trunk: bool = True):
        super().__init__(n_states, n_actions, hidden, shared_trunk)
        self.obs_norm = RunningNorm(n_states)  # shared by both trunks

    def make_trunk(self, n_states: int, hidden: tuple[int, ...]) -> tuple[nn.Module, int]:
        if not hidden or len(set(hidden)) != 1:
            raise ValueError("arch 'simba' needs run.hidden to list its width once per block, e.g. "
                             f"[256, 256] for 2 blocks of width 256; got {list(hidden)}")
        width = hidden[0]
        embed = nn.Linear(n_states, width)
        nn.init.orthogonal_(embed.weight)
        nn.init.zeros_(embed.bias)
        return nn.Sequential(embed, *(SimbaBlock(width) for _ in hidden), nn.LayerNorm(width)), width

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return super().forward(self.obs_norm(obs))

    def observe(self, obs: torch.Tensor) -> None:
        self.obs_norm.update(obs)


class EntityActorCritic(ActorCritic):
    """A transformer over the pets and items, with pointer-style action logits (entity.py).
    hidden has one entry per transformer layer, all equal to the width: (128, 128) is width 128 with
    2 layers. shared_trunk=False gives the value head an encoder of its own. Only fits SapEnv's
    observations and actions."""

    def __init__(self, n_states: int, n_actions: int, hidden: tuple[int, ...] = (128, 128),
                 shared_trunk: bool = True):
        super().__init__(n_states, n_actions, hidden, shared_trunk)

    def make_trunk(self, n_states: int, hidden: tuple[int, ...]) -> tuple[nn.Module, int]:
        return make_encoder(n_states, hidden)

    def make_heads(self, last: int, n_actions: int) -> tuple[nn.Module, nn.Module]:
        return make_pointer_head(last, n_actions), value_layer(last)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(obs)  # (B, N_TOKENS, width)
        z_value = z if self.value_trunk is None else self.value_trunk(obs)
        pooled = z_value[..., TOKENS[POOLED], :].squeeze(-2)
        return self.policy_head(z), self.value_head(pooled).squeeze(-1)


# Architectures by RunConfig.arch. A new one only needs a constructor
# `(n_states, n_actions, run_cfg) -> nn.Module` exposing forward(obs) -> (logits, value),
# distribution(obs, mask), act(obs, mask), observe(obs), n_states and n_actions like ActorCritic
# (subclassing it is the easy way).
def _from_run_config(cls):
    return lambda n_states, n_actions, cfg: cls(
        n_states, n_actions, hidden=tuple(cfg.hidden), shared_trunk=getattr(cfg, "shared_trunk", True))


def _dueling(n_states, n_actions, cfg):
    from agents.dqn.network import DuelingQNetwork  # lazy: it builds on this module

    return _from_run_config(DuelingQNetwork)(n_states, n_actions, cfg)


ARCHS = {
    "mlp": _from_run_config(ActorCritic),
    "simba": _from_run_config(SimbaActorCritic),
    "entity": _from_run_config(EntityActorCritic),
    "dueling": _dueling,
}
Q_ARCHS = ("dueling",)  # networks that output Q-values, trained by agents/dqn


def require_policy_arch(cfg) -> None:
    """Refuse to train a Q-network as a policy. Its distribution() is a near-greedy softmax of Q-values:
    it plays, but PPO's log-probs, entropy and value loss mean nothing on it."""
    if cfg.run.arch in Q_ARCHS:
        raise ValueError(f"run.arch={cfg.run.arch} is a Q-network: train it with `python -m agents.dqn.run` "
                         "(configs/experiments/dqn.yaml), or pick a policy network: "
                         f"{', '.join(a for a in ARCHS if a not in Q_ARCHS)}")


def build_model(cfg, n_states: int, n_actions: int) -> nn.Module:
    """The network `cfg.run.arch` names (default "mlp" = ActorCritic with `cfg.run.hidden`).
    cfg: an ExperimentConfig, or its RunConfig (anything with arch and hidden; shared_trunk is optional)."""
    cfg = getattr(cfg, "run", cfg)
    arch = getattr(cfg, "arch", "mlp") or "mlp"
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; known: {sorted(ARCHS)}")
    return ARCHS[arch](n_states, n_actions, cfg)

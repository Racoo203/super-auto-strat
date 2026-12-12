"""Dueling Q-network with illegal-action masking (run.arch "dueling").

    z = trunk(obs)
    Q(s, a) = V(s) + A(s, a) - mean over the LEGAL a' of A(s, a')        (Wang et al., ICML 2016)

The mean runs over the legal actions only. Illegal actions never get a target, so their advantages
are arbitrary numbers; averaged in, they would shift the Q-value of every legal action. Illegal
entries of Q are MASKED_LOGIT, so a max or argmax never picks one.

The class has the interface of ActorCritic, so the code that plays and measures policies (evaluate,
benchmark, league, watch, replay) takes a DQN checkpoint as it is. That code samples from
distribution() by default, so distribution() is the greedy policy in softmax form:

    pi(a|s) = softmax over the legal actions of Q(s, a) / GREEDY_TEMPERATURE

With a temperature of 0.001 an action whose Q is 0.01 below the best is already about e^-10 times as
likely. Only near-ties are really sampled, and they cost little: by the network's own estimate a sampled
action is worth at most temperature * log(number of legal actions) < 0.005 less than the best one.
Exploration (epsilon-greedy) is the trainer's business, not the network's: see explore.py.
"""

import torch
from torch import nn
from torch.distributions import Categorical

from ..ppo.core.network import MASKED_LOGIT, ActorCritic

GREEDY_TEMPERATURE = 1e-3  # distribution(): softmax(Q / this), so sampling is (almost) the argmax


def dueling_q(value: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Q (B, n_actions) from V(s) (B,) and raw advantages (B, n_actions), centred on the legal actions'
    mean. mask: bool, True where legal. Illegal entries are MASKED_LOGIT."""
    n_legal = mask.sum(-1, keepdim=True).clamp(min=1)
    mean = torch.where(mask, advantages, torch.zeros_like(advantages)).sum(-1, keepdim=True) / n_legal
    q = value.unsqueeze(-1) + advantages - mean
    return torch.where(mask, q, torch.full_like(q, MASKED_LOGIT))


class DuelingQNetwork(ActorCritic):
    """An MLP trunk (run.hidden, as ActorCritic's) with a value head and an advantage head.
    shared_trunk=False gives the value head a trunk of its own.

    The advantage head is not called policy_head on purpose: with the same names the weights of an
    actor-critic would load into a Q-network, and the other way round, without an error."""

    def __init__(self, n_states: int, n_actions: int, hidden: tuple[int, ...] = (2048, 1024, 512),
                 shared_trunk: bool = True):
        nn.Module.__init__(self)  # not ActorCritic's: it would make a policy head
        self.n_states, self.n_actions = n_states, n_actions
        self.trunk, last = self.make_trunk(n_states, hidden)
        self.advantage_head, self.value_head = self.make_heads(last, n_actions)
        self.value_trunk = None if shared_trunk else self.make_trunk(n_states, hidden)[0]

    def q_values(self, obs: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Q(s, .) as (B, n_actions); MASKED_LOGIT where illegal."""
        z = self.trunk(obs)
        z_value = z if self.value_trunk is None else self.value_trunk(obs)
        return dueling_q(self.value_head(z_value).squeeze(-1), self.advantage_head(z), action_mask)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor | None = None):
        """(Q-values (B, n_actions), value (B,)), the value being the best legal action's Q. Without a
        mask every action counts as legal: only good for measuring activations (diag/*)."""
        if action_mask is None:
            action_mask = torch.ones(*obs.shape[:-1], self.n_actions, dtype=torch.bool, device=obs.device)
        q = self.q_values(obs, action_mask)
        return q, q.max(-1).values

    def distribution(self, obs: torch.Tensor, action_mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        """The (almost) greedy policy over the legal actions (module doc), and max over them of Q(s, a)."""
        q, best = self(obs, action_mask)
        logits = (q - best.unsqueeze(-1)) / GREEDY_TEMPERATURE
        return Categorical(logits=torch.where(action_mask, logits, torch.full_like(logits, MASKED_LOGIT))), best

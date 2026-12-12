"""Masked n-step double DQN: an off-policy, value-based baseline next to PPO.

  network.py      DuelingQNetwork: Q(s, a) with the dueling mean over the legal actions
  replay.py       uniform n-step replay (per-step discounts, windows that stop at the end of a game)
  losses.py       the double-DQN target over legal next actions, one optimizer step
"""

from .losses import double_q_target, dqn_step
from .network import GREEDY_TEMPERATURE, DuelingQNetwork, dueling_q
from .replay import Batch, ReplayBuffer, n_step_targets

__all__ = [
    "Batch", "DuelingQNetwork", "GREEDY_TEMPERATURE", "ReplayBuffer", "double_q_target", "dqn_step", "dueling_q",
    "n_step_targets",
]

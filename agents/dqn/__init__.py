"""Masked n-step double DQN: an off-policy, value-based baseline next to PPO.

  network.py      DuelingQNetwork: Q(s, a) with the dueling mean over the legal actions
"""

from .network import GREEDY_TEMPERATURE, DuelingQNetwork, dueling_q

__all__ = ["GREEDY_TEMPERATURE", "DuelingQNetwork", "dueling_q"]

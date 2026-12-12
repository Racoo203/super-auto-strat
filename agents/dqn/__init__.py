"""Masked n-step double DQN: an off-policy, value-based baseline next to PPO.

  run.py          one long run from a terminal, resumable    (python -m agents.dqn.run)
  train.py        train(cfg, run_name): the full loop; the config keys it uses
  network.py      DuelingQNetwork: Q(s, a) with the dueling mean over the legal actions
  replay.py       uniform n-step replay (per-step discounts, windows that stop at the end of a game)
  explore.py      epsilon-greedy acting over the legal actions
  losses.py       the double-DQN target over legal next actions, one optimizer step

The config group is agents/ppo/config.py: DQNConfig. The envs, ghost pool, evaluation, checkpoints and run
tracking are agents/ppo's.
"""

from .explore import epsilon_greedy
from .losses import double_q_target, dqn_step
from .network import GREEDY_TEMPERATURE, DuelingQNetwork, dueling_q
from .replay import Batch, ReplayBuffer, n_step_targets
from .train import Learner, check_config, train

__all__ = [
    "Batch", "DuelingQNetwork", "GREEDY_TEMPERATURE", "Learner", "ReplayBuffer", "check_config", "double_q_target",
    "dqn_step", "dueling_q", "epsilon_greedy", "n_step_targets", "train",
]

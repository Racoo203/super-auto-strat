"""Launch one DQN training run from a terminal: the value-based counterpart of `python -m agents.ppo.run`.

    E=configs/experiments/dqn.yaml
    python -m agents.dqn.run --config $E --name dqn
    python -m agents.dqn.run --config $E --name dqn --resume          # after a crash/interrupt
    python -m agents.dqn.run --config $E --name dqn dqn.lr=3e-4 run.n_updates=8000
    python -m agents.dqn.run --config $E --print-config               # show the resolved config

It takes the same arguments and follows the same rules (agents/ppo/cli/run.py): settings are layered
defaults < config files < --from-trial < `group.key=value` overrides, everything goes to runs/<name>/,
--resume refuses a changed config unless --force and exits at once when the run has reached run.n_updates,
and SIGTERM saves latest.pt. run.arch must be "dueling", and PPO-only settings are refused
(agents/dqn/train.py: check_config). --resume refills the replay buffer before it goes on learning.
"""

import sys

from ..ppo.cli.run import launch, parse_args
from .train import train


def main(argv=None) -> None:
    launch(parse_args(argv, description=__doc__), train)


if __name__ == "__main__":  # required: async envs spawn subprocesses (see agents/ppo/core/envs.py)
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; latest checkpoint saved, relaunch with --resume", file=sys.stderr)
        sys.exit(130)

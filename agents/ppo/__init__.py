"""PPO, one concept per module, grouped by role:

  config.py            ExperimentConfig (run, ppo, selfplay, eval, env groups), device
  train.py             train(cfg, run_name): the full loop + metrics, evals, checkpoints
  experiments.py       Run: Optuna trial (runs/optuna.db) + TensorBoard + metrics.jsonl; load_runs()

core/: the building blocks

  network.py      ActorCritic (policy logits + V(s)), masked action sampling; SimbaActorCritic,
                  EntityActorCritic
  entity.py       entity encoder (a token per pet / item slot) and pointer-style action logits
  envs.py         N parallel environments (vector env)
  rollout.py      run pi_old for T steps into the buffer
  buffer.py       (T, N) rollout storage + minibatching
  advantages.py   GAE (pure function)
  losses.py       one function per loss term
  tracking.py     episode stats (return, length, win/wins) for logging
  policies.py     PolicySet: several policies sharing one vector env (seat -> policy id)
  diagnostics.py  network capacity: dormant units, effective rank, param count (diag/*)
  checkpoints.py  save_checkpoint / load_checkpoint / prune_checkpoints

selfplay/: opponents

  pool.py         self-play: teams that fought -> ghost pool -> every seat's opponents

evaluation/: measuring policies

  evaluate.py     play_episode / evaluate: full games with every decision recorded (replays);
                  ghosts_from / head_to_head: one policy against another's ghosts
  benchmark.py    fixed benchmark ghost pools: build, load, score (python -m agents.ppo.benchmark)
  ratings.py      Bradley-Terry fit + TrueSkill on match results, Elo scale
  league.py       ratings league: players, Swiss pairing, ratings CSVs (python -m agents.ppo.league)
  validate.py     rerun the top tuning trials with more seeds (python -m agents.ppo.validate)

analysis/: looking at and reusing collected data

  tables.py       replays + ghost pools as DataFrames (games, battles, pets, actions, ghosts)
  report.py       one HTML page per run / comparison         (python -m agents.ppo.report)
  datasets.py     logged rollouts (.npz) + battle table export (python -m agents.ppo.datasets)
  distill.py      teacher (checkpoint or scripted bot) -> new network  (python -m agents.ppo.distill)
  cloning.py      distill.py's parts for a bot teacher: labelled games, value targets, loss, training steps
  guided_search.py  the turn-search bot with the policy as action prior and V(s) on its end states
  expert.py       expert iteration: that search teaches the network, repeat  (python -m agents.ppo.expert)

cli/: terminal entry points

  run.py          one long run from a terminal, resumable    (python -m agents.ppo.run)
  tune.py         Optuna hyperparameter search               (python -m agents.ppo.tune)
  sweep.py        a fixed list of variants x seeds          (python -m agents.ppo.sweep)
  watch.py        watch a policy play live, as text          (python -m agents.ppo.watch)
  replay.py       summarize / step through recorded games   (python -m agents.ppo.replay)

Every command keeps its short name: agents/ppo/<name>.py is a thin entry point that runs the real
module (python -m agents.ppo.run runs agents/ppo/cli/run.py) and aliases it on import.
"""

from .core.advantages import compute_gae
from .core.buffer import RolloutBuffer
from .core.checkpoints import load_checkpoint, load_weights, prune_checkpoints, save_checkpoint
from .config import (
    EnvConfig, EvalConfig, ExperimentConfig, PPOParams, RunConfig, SelfPlayConfig, get_device,
)
from .core.envs import make_vec_env
from .evaluation.evaluate import (
    EpisodeRecord, Policy, evaluate, ghosts_from, head_to_head, load_replays, play_episode,
    save_replays,
)
from .experiments import Run, load_metrics, load_runs
from .core.losses import entropy_bonus, pg_loss, policy_loss, ppo_clip_loss, value_loss
from .core.network import ARCHS, ActorCritic, build_model
from .core.policies import PolicySet, seat_policies
from .core.rollout import collect_rollout
from .selfplay.pool import harvest, make_pool, push_opponents
from .core.tracking import EpisodeStats, EpisodeTracker
from .train import TrainResult, ppo_update, train

__all__ = [
    "ARCHS", "ActorCritic", "EpisodeRecord", "EpisodeStats", "EpisodeTracker", "EnvConfig", "EvalConfig",
    "ExperimentConfig", "PPOParams", "Policy", "PolicySet", "RunConfig", "SelfPlayConfig",
    "RolloutBuffer", "Run", "TrainResult", "collect_rollout", "compute_gae", "entropy_bonus",
    "build_model", "evaluate", "get_device", "ghosts_from", "harvest", "head_to_head", "load_checkpoint",
    "load_metrics", "load_replays", "load_runs", "load_weights", "make_pool", "make_vec_env", "play_episode",
    "pg_loss", "policy_loss", "ppo_clip_loss", "ppo_update", "prune_checkpoints", "push_opponents", "save_checkpoint",
    "save_replays", "seat_policies", "train", "value_loss",
]

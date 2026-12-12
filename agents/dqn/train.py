"""The DQN training loop: n-step double DQN with a dueling network and illegal actions masked everywhere.

    from agents.dqn import train
    from agents.ppo.config import load_config
    train(load_config("configs/experiments/dqn.yaml"), "dqn")

(or `python -m agents.dqn.run --config configs/experiments/dqn.yaml --name dqn`)

Everything but the learning rule is PPO's own code: the vector env, the ghost pool, the evaluations, the
objective, checkpoints and run tracking (agents/ppo). An update is the same amount of play as a PPO update,
run.n_envs * ppo.n_steps env steps, so run.n_updates, eval.every and every metric's x-axis mean the same.

Per update:
  1. play ppo.n_steps steps in every env, epsilon-greedily over the legal actions, into the replay buffer;
     once it holds dqn.learning_starts transitions, every dqn.train_every env steps take one gradient step
     on a uniformly drawn batch (losses.py), and every dqn.target_update_every gradient steps copy the
     network into the target network;
  2. the teams that fought become ghosts, and every seat gets opponents from the new pool;
  3. log train/*, ghosts/*, perf/sps (as PPO) and dqn/* (docs/metrics.md); every eval.every updates evaluate,
     measure diag/* on the newest observations, save latest.pt and, if the objective improved, best.pt.

train/* describes the epsilon-greedy play of the training games, so it lags the greedy policy that eval/*
measures, above all while epsilon is high.

Config keys (check_config refuses the ones that would silently do nothing):
  run       all but log_rollouts_every; arch must be a Q-network ("dueling")
  ppo       only n_steps, gamma and gamma_mode
  selfplay  one policy, uniform sampling; the rest as in PPO
  eval, env all
  dqn       all

Resuming restores the network, the target network, the optimizer, the step counters (and with them epsilon)
and the ghost pool. The replay buffer is not saved: it refills with the resumed policy's play, and no
gradient step is taken until it holds dqn.learning_starts transitions again.
"""

import copy
import random
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import fields

import numpy as np
import torch

from ..ppo.config import DQNConfig, ExperimentConfig, PPOParams, get_device
from ..ppo.core.checkpoints import load_weights, prune_checkpoints, save_checkpoint
from ..ppo.core.diagnostics import network_diagnostics, param_count
from ..ppo.core.envs import make_vec_env
from ..ppo.core.network import Q_ARCHS, build_model
from ..ppo.core.rollout import step_gammas
from ..ppo.core.tracking import EpisodeTracker, summarize_episodes, summarize_rounds
from ..ppo.experiments import Run
from ..ppo.selfplay.pool import harvest, make_pool, push_opponents, random_opponent_fraction
from ..ppo.train import (
    TrainResult, _progress_line, _restore_pool, _resume_from, objective_for, open_benchmark, run_evals,
)
from .explore import epsilon_greedy
from .losses import dqn_step
from .replay import ReplayBuffer

STUDY_NAME = "dqn"  # Optuna study: apart from "ppo", whose hyperparameters a DQN trial doesn't use
PPO_KEYS = ("n_steps", "gamma", "gamma_mode")  # the ppo.* keys DQN reads


def check_config(cfg: ExperimentConfig) -> None:
    """Raise ValueError for a config DQN can't run, or one that sets a key DQN would ignore."""
    cfg.validate()
    problems = []
    if cfg.run.arch not in Q_ARCHS:
        problems.append(f"run.arch must be a Q-network ({', '.join(Q_ARCHS)}), not {cfg.run.arch!r}")
    default = PPOParams()
    unused = [f"ppo.{f.name}" for f in fields(PPOParams)
              if f.name not in PPO_KEYS and getattr(cfg.ppo, f.name) != getattr(default, f.name)]
    if unused:
        problems.append(f"{', '.join(unused)}: PPO settings with no effect here (DQN has its own in the dqn group, "
                        f"and reads only {', '.join('ppo.' + k for k in PPO_KEYS)})")
    if cfg.pbt.enabled:
        problems.append("pbt.enabled: population-based training is PPO only")
    if cfg.selfplay.opponent not in ("ghosts", "random"):
        problems.append(f"selfplay.opponent must be 'ghosts' or 'random', not {cfg.selfplay.opponent!r}")
    if cfg.selfplay.n_policies != 1:
        problems.append("selfplay.n_policies must be 1: DQN trains one network")
    if cfg.selfplay.sampling != "uniform":
        problems.append("selfplay.sampling must be 'uniform': PFSP weighs sources, and with one policy there is one")
    if cfg.run.log_rollouts_every:
        problems.append("run.log_rollouts_every: logged rollouts hold PPO's log-probs and advantages")
    rows = cfg.dqn.buffer_size // cfg.run.n_envs
    first = cfg.run.n_envs * (cfg.dqn.n_step + 1)  # transitions that make one whole window
    if not first <= cfg.dqn.learning_starts <= rows * cfg.run.n_envs:
        problems.append(f"dqn.learning_starts={cfg.dqn.learning_starts} must be between {first} (one {cfg.dqn.n_step}-step "
                        f"window in each of {cfg.run.n_envs} envs) and what the buffer holds, {rows * cfg.run.n_envs}")
    if problems:
        raise ValueError("this config doesn't work with agents.dqn:\n  " + "\n  ".join(problems))


class Learner:
    """The network, its target network, the optimizer, and the two step counters that drive the schedules."""

    def __init__(self, model, params: DQNConfig):
        self.model, self.params = model, params
        self.target = copy.deepcopy(model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=params.lr, eps=1.5e-4)  # Rainbow's eps
        self.env_steps = 0   # env steps played, all envs together: sets epsilon
        self.grad_steps = 0  # gradient steps taken: sets the target network updates
        self._owed = 0       # env steps played since the last gradient step (while learning)

    @property
    def epsilon(self) -> float:
        return self.params.epsilon_at(self.env_steps)

    def sync_target(self) -> None:
        self.target.load_state_dict(self.model.state_dict())

    def played(self, n: int, replay: ReplayBuffer, device) -> list[dict[str, float]]:
        """Account for n new env steps and take the gradient steps they are due. Returns their stats."""
        self.env_steps += n
        if len(replay) < self.params.learning_starts:
            return []
        self._owed += n
        stats = []
        while self._owed >= self.params.train_every:
            self._owed -= self.params.train_every
            batch = replay.sample(self.params.batch_size, device)
            stats.append(dqn_step(self.model, self.target, self.optimizer, batch, self.params.max_grad_norm))
            self.grad_steps += 1
            if self.grad_steps % self.params.target_update_every == 0:
                self.sync_target()
        return stats

    def state(self) -> dict:
        """What a checkpoint holds besides the network and the optimizer, under "dqn"."""
        return {"target": self.target.state_dict(), "env_steps": self.env_steps, "grad_steps": self.grad_steps}

    def load_state(self, state: dict) -> None:
        self.target.load_state_dict(state["target"])
        self.env_steps, self.grad_steps = state["env_steps"], state["grad_steps"]


def train(
    cfg: ExperimentConfig,
    run_name: str | None = None,
    *,
    storage: str | None = None,
    env_kwargs: dict | None = None,
    log_every: int = 1,
    log_fn: Callable[[str], None] | None = print,
    resume: bool = False,
    study_name: str = STUDY_NAME,
    user_attrs: dict | None = None,
) -> TrainResult:
    """Train a DQN and track the run. See the module docstring; the arguments are those of
    agents.ppo.train.train, without Optuna's trial and prune."""
    check_config(cfg)
    device = get_device()
    torch.manual_seed(cfg.run.seed)
    env_kwargs = {**cfg.env_kwargs(), **(env_kwargs or {})}
    selfplay = cfg.selfplay.opponent == "ghosts"
    n_envs = cfg.run.n_envs
    objective = objective_for(cfg)
    bench_pool, bench_header = open_benchmark(cfg, log_fn)  # before the Run opens, as in PPO

    with Run(cfg, run_name, storage=storage, resume=resume, study_name=study_name) as run:
        attrs = {"algo": "dqn", "device": str(device), "objective": objective}
        if bench_header is not None:
            attrs.update(benchmark=cfg.eval.benchmark, benchmark_name=bench_header["benchmark"])
        for k, v in {**attrs, **(user_attrs or {})}.items():
            run.set_user_attr(k, v)
        envs, obs, mask = make_vec_env(n_envs, async_envs=cfg.run.async_envs, seed=cfg.run.seed, **env_kwargs)
        n_states, n_actions = envs.single_observation_space.shape[0], int(envs.single_action_space.n)
        model = build_model(cfg, n_states, n_actions).to(device)
        run.set_user_attr("n_params", param_count(model))
        learner = Learner(model, cfg.dqn)
        replay = ReplayBuffer(cfg.dqn.buffer_size, n_envs, n_states, n_actions, cfg.dqn.n_step, seed=cfg.run.seed)
        tracker = EpisodeTracker(n_envs)
        seat_policy = np.zeros(n_envs, dtype=int)  # every seat is played by the one network
        pool, pool_rng = make_pool(cfg.selfplay), random.Random(cfg.run.seed)
        ckpt_dir, ghost_dir = run.dir / "checkpoints", run.dir / "ghosts"

        loaded: list[dict] = []
        start_update = _resume_from(ckpt_dir, [model], [learner.optimizer], device, cfg.run.allow_engine_mismatch,
                                    loaded) if resume else 0
        if start_update:
            learner.load_state(loaded[0]["dqn"])
            run.set_user_attr("resumed_from_update", start_update)
        elif cfg.run.init_from:  # warm start from another DQN checkpoint: weights only
            load_weights(cfg.run.init_from, [model], device, cfg.run.allow_engine_mismatch)
            learner.sync_target()
            run.set_user_attr("init_from", cfg.run.init_from)
            if log_fn:
                log_fn(f"weights from {cfg.run.init_from}")
        if selfplay:
            restored = _restore_pool(pool, ghost_dir / "latest.jsonl", cfg, pool_rng, resumed=bool(start_update))
            if log_fn and restored:
                log_fn(restored)
            if len(pool):
                push_opponents(envs, seat_policy, pool, cfg.selfplay)

        done_update = start_update - 1  # the last update that finished: what checkpoints record, as in PPO

        def save(name: str, **extra) -> None:
            save_checkpoint(ckpt_dir / f"{name}.pt", model, learner.optimizer, cfg, done_update, run=run.name,
                            policy=0, dqn=learner.state(), **extra)

        def save_pool(update: int | None = None) -> None:
            if selfplay and len(pool):
                meta = {"run": run.name, "update": done_update}
                pool.save(ghost_dir / "latest.jsonl", **meta)
                if update is not None:
                    pool.save(ghost_dir / f"update_{update:04d}.jsonl", **meta)

        if log_fn:
            mode = "DQN, " + ("self-play" if selfplay else "vs random teams")
            resume_note = (f", resuming from update {start_update}: refilling the replay buffer to "
                           f"{cfg.dqn.learning_starts:,} transitions before learning goes on") if start_update else ""
            log_fn(f"run '{run.name}' -> {run.dir}  (trial #{run.trial.number}, {device}, {mode}{resume_note})")
        try:
            for update in range(start_update, cfg.run.n_updates):
                t0 = time.time()
                stats: dict[str, list[float]] = defaultdict(list)
                for _ in range(cfg.ppo.n_steps):
                    action = epsilon_greedy(
                        model, torch.as_tensor(obs, dtype=torch.float32, device=device),
                        torch.as_tensor(mask, dtype=torch.bool, device=device), learner.epsilon).cpu().numpy()
                    next_obs, reward, terminated, truncated, info = envs.step(action)
                    done = np.logical_or(terminated, truncated)  # truncation ends the game too, as in compute_gae
                    replay.add(obs, mask, action, reward, done,
                               step_gammas(info, n_envs, cfg.ppo.gamma, cfg.ppo.gamma_mode))
                    tracker.update(reward, done, info)
                    obs, mask = next_obs, info["action_mask"]
                    for s in learner.played(n_envs, replay, device):
                        for k, v in s.items():
                            stats[k].append(v)
                done_update = update
                episodes, battles, rounds = tracker.pop(), tracker.pop_battles(), tracker.pop_rounds()
                if selfplay:  # this update's teams become the next one's opponents
                    harvest(envs, seat_policy, pool, pool_rng)
                    push_opponents(envs, seat_policy, pool, cfg.selfplay)

                metrics = {k: float(np.mean(v)) for k, v in stats.items()}  # {} until learning starts
                metrics.update({"dqn/epsilon": learner.epsilon, "dqn/replay_size": float(len(replay)),
                                "dqn/env_steps": float(learner.env_steps), "dqn/grad_steps": float(learner.grad_steps)})
                metrics.update(summarize_episodes(episodes, prefix="train/"))
                metrics.update(summarize_rounds([r.shop_actions for r in rounds], [r.forced for r in rounds], "train/"))
                metrics["perf/sps"] = cfg.batch_size / (time.time() - t0)
                if selfplay:
                    metrics["ghosts/pool_size"] = float(len(pool))
                    if battles:
                        metrics["ghosts/random_frac"] = random_opponent_fraction([b.source for b in battles])

                if cfg.eval.every and ((update + 1) % cfg.eval.every == 0 or update == cfg.run.n_updates - 1):
                    metrics.update(network_diagnostics(model, replay.newest_obs(cfg.ppo.n_steps).to(device)))
                    ev, sp_metrics = run_evals([model], cfg, update, run.dir / "replays", bench_pool=bench_pool,
                                               pool=pool if selfplay else None, env_kwargs=env_kwargs)
                    metrics.update({**ev, **sp_metrics})
                    save_pool(update)
                    save("latest")
                    if run.report(update, ev[objective]):
                        save("best", **ev)
                if cfg.run.checkpoint_every and (update + 1) % cfg.run.checkpoint_every == 0:
                    save(f"update_{update:04d}")
                    prune_checkpoints(ckpt_dir, keep=cfg.run.keep_checkpoints)

                run.log(update, metrics)
                if log_fn and (update % log_every == 0 or "eval/win_rate" in metrics):
                    log_fn(_progress_line(update, metrics))
        finally:
            try:
                envs.close()  # can raise if workers already died (e.g. SIGTERM'd)
            finally:
                if done_update >= start_update:  # whatever happened, keep the latest weights
                    save("latest")
                    save_pool()

    return TrainResult(run.name, run.dir, run.best_value, model, [model])

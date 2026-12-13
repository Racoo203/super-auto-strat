"""The PPO training loop (formerly inline in notebooks/PPO.ipynb), with tracking.

    from agents.ppo import ExperimentConfig, train
    cfg = ExperimentConfig.from_flat
    result = train(cfg(n_updates=300), "baseline")                   # shared-policy self-play
    result = train(cfg(n_updates=300, n_policies=2), "duel")         # two agents vs each other
    result = train(cfg(n_updates=300, opponent="random"), "random")  # the original setup

(or a YAML file: agents.ppo.config.load_config, `python -m agents.ppo.run --config ...`)

Opponents (cfg.selfplay.opponent):
    "random"  every seat fights random teams.
    "ghosts"  self-play: seats fight teams the policies built (sap/ghosts.py, selfplay/pool.py).
              cfg.selfplay.n_policies > 1 trains that many agents at once, env i played by policy i % P.
              The first update fights random teams while the pool fills up.

Per update it logs (TensorBoard + metrics.jsonl, see experiments.py):
    train/*   episodes finished this update: ret, length, win_rate, wins, losses, lives, rounds;
              rounds ended this update: shop_actions_per_round{,_p90,_max}, forced_end_turn_rate
    loss/*    policy, value, entropy, approx_kl, clip_frac, explained_var; while the KL penalty to a
              warm start's teacher is on (below): bc_kl, bc_kl_coef
    ghosts/*  self-play: pool size, share of battles fought against random teams, PFSP sampling entropy
    diag/grad_norm  gradient norm before clipping
    perf/sps  environment steps per second
and at each eval, on the rollout just trained on (core/diagnostics.py; how to read them: docs/metrics.md):
    diag/*    network capacity: dormant units per layer, effective rank, parameter count
With several policies, policy 0 keeps the plain names and policy p logs train/p{p}/*, loss/p{p}/*, diag/p{p}/*.

Every cfg.eval.every updates it plays cfg.eval.episodes games on fixed seeds against random teams
(eval/*: a sanity floor; self-play win rates drift toward 50% and say little) and saves them as
runs/<run>/replays/update_XXXX.jsonl. With cfg.eval.benchmark set it also plays policy 0 against that
fixed benchmark (agents/ppo/evaluation/benchmark.py; eval/bench/*, replays/bench/update_XXXX.jsonl). It reports
objective_for(cfg) to Optuna and saves checkpoints; best.pt follows the same metric:
    benchmark set   eval/bench/win_rate   games won against the benchmark ghosts
                    (eval/bench/battle_win_rate, battles won, with cfg.eval.objective="battle_win_rate")
    no benchmark    eval/battle_win_rate  battles won vs random teams (the old objective, with a warning)
With ghosts it also plays policy 0 against the live pool (eval/vs_ghosts/*), against the frozen
imports alone when cfg.selfplay.ghosts_from loaded some (eval/vs_imported/*) and, with 2+ policies, against
policy 1's own ghosts (eval/h2h_p0_vs_p1/*); those games go to replays/<kind>/update_XXXX.jsonl.
cfg.eval.benchmark_only plays the benchmark games and none of the others (cheaper evals, for tuning).
The ghost pool is saved at each eval and on exit (ghosts/latest.jsonl, plus ghosts/update_XXXX.jsonl
at each eval) and restored on resume, with the PFSP win-rate table (ghosts/pfsp.json;
cfg.selfplay.sampling="pfsp" draws opponents by it, selfplay/pfsp.py). cfg.run.log_rollouts_every > 0 keeps every k-th rollout as
rollouts/update_XXXX.npz (agents/ppo/analysis/datasets.py). cfg.run.init_from warm-starts every policy.
cfg.ppo.bc_kl_coef > 0 adds bc_kl_coef * KL(teacher || policy) to every policy's loss, the teacher being
the frozen cfg.run.init_from network, so PPO doesn't wash the warm start out at once. The coefficient
falls linearly to 0 over the first cfg.ppo.bc_kl_updates updates, then the teacher is dropped.
With cfg.pbt.enabled (population-based training, selfplay/pbt.py) the policies are a population
(plus an exploiter with cfg.pbt.exploiter), each with its own genes (lr, entropy_coef, clip_eps,
gae_lambda, ghost_history_prob). Every cfg.pbt.interval updates the members are scored (benchmark
game win rate + in-population TrueSkill), the worst copy the best and perturb their genes; the
step is appended to runs/<run>/pbt.jsonl, logged as pbt/*, and every latest*.pt is saved with its
member (genes, lineage), which --resume restores.
Checkpoints: latest.pt / best.pt are policy 0; other policies get latest_p1.pt, best_p1.pt, ...
cfg.run.keep_checkpoints caps how many numbered update_XXXX.pt checkpoints are kept per policy.
If training crashes or is interrupted, latest.pt is still written and the trial is marked FAIL.
train(cfg, run_name, resume=True) continues runs/<run_name>/checkpoints/latest*.pt instead of
starting over (see agents/ppo/cli/run.py for a script that can relaunch with --resume after a crash).
A non-finite loss (training diverged) raises instead of quietly burning the rest of n_updates.
"""

import json
import random
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sap.ghosts import IMPORTED_SOURCE, SAMPLING_MODES, GhostOpponent, GhostPool
from sap.version import check_engine

from .core.advantages import compute_gae
from .core.buffer import RolloutBuffer
from .core.diagnostics import network_diagnostics, param_count
from .core.checkpoints import load_checkpoint, load_weights, prune_checkpoints, save_checkpoint
from .config import ExperimentConfig, PPOParams, get_device
from .core.envs import make_vec_env
from .evaluation.evaluate import evaluate, head_to_head, save_replays, summarize_records
from .experiments import Run
from .core.losses import entropy_bonus, masked_kl, policy_loss, value_loss
from .core.network import ActorCritic, build_model, require_policy_arch
from .core.policies import PolicySet, seat_policies
from .core.rollout import collect_rollout
from .selfplay import pbt
from .selfplay.pfsp import PFSP_FILE, WinRateTable, pfsp_entropy
from .selfplay.pool import (
    harvest, import_ghosts, make_pool, opponent_sources, push_opponents, random_opponent_fraction,
)
from .core.tracking import EpisodeTracker, summarize_episodes, summarize_rounds


# The eval metric reported to Optuna (the trial value) and used to pick best.pt: objective_for(cfg).
# With a benchmark: games won against it (docs/decisions/0002-objective.md), or battles won with
# eval.objective "battle_win_rate" (docs/decisions/0007-tuning-objective.md).
BENCH_OBJECTIVE = "eval/bench/win_rate"
# Without one: battles won vs random teams. It keeps improving after eval/win_rate saturates, but
# random teams are weak, so it saturates too and can't measure play against strong teams.
LEGACY_OBJECTIVE = "eval/battle_win_rate"


FINAL_EVALS = 3  # evals averaged into TrainResult.final_objective (validate.py's table averages as many)


def objective_for(cfg: ExperimentConfig) -> str:
    """The metric a run with this config is ranked by."""
    return f"eval/bench/{cfg.eval.objective}" if cfg.eval.benchmark else LEGACY_OBJECTIVE


@dataclass
class TrainResult:
    run_name: str
    run_dir: Path
    best_objective: float | None             # best objective_for(cfg) seen (= a plain run's Optuna value)
    model: ActorCritic                       # policy 0
    models: list[ActorCritic] | None = None  # every policy (index = policy id)
    # mean objective of the last FINAL_EVALS evals (a tuning trial's value). Set by this module's train only.
    final_objective: float | None = None


def ppo_update(model, optimizer, buffer: RolloutBuffer, params: PPOParams, envs=None, *,
               teacher=None, bc_kl_coef: float = 0.0) -> dict[str, float]:
    """K epochs of minibatch updates on the collected batch. Returns mean loss diagnostics.

    envs: only these env columns (this policy's seats, when several policies share the buffer).
    teacher, bc_kl_coef: add bc_kl_coef * KL(teacher || model) to the loss (PPOParams.bc_kl_coef_at)."""
    params = params.effective()  # algo "reinforce" / "a2c": one epoch, one whole-batch minibatch
    stats: dict[str, list[float]] = {k: [] for k in ("policy", "value", "entropy", "approx_kl", "clip_frac")}
    grad_norms: list[float] = []  # before clipping
    use_teacher = teacher is not None and bc_kl_coef > 0
    if use_teacher:
        stats["bc_kl"] = []
    for _ in range(params.n_epochs):
        for mb in buffer.minibatches(params.minibatch_size, envs):
            dist, new_values = model.distribution(mb["obs"], mb["masks"])
            new_log_probs = dist.log_prob(mb["actions"])
            entropy = dist.entropy()

            advantages = mb["advantages"]
            if params.normalize_advantage:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            pl = policy_loss(params.algo, new_log_probs, mb["log_probs"], advantages, params.clip_eps)
            vl = value_loss(new_values, mb["returns"])
            ent = entropy_bonus(entropy)
            loss = pl + params.value_coef * vl - params.entropy_coef * ent
            if use_teacher:
                with torch.no_grad():
                    teacher_dist, _ = teacher.distribution(mb["obs"], mb["masks"])
                bc_kl = masked_kl(teacher_dist.logits, dist.logits, mb["masks"])
                loss = loss + bc_kl_coef * bc_kl
                stats["bc_kl"].append(bc_kl.item())
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite PPO loss (policy={pl.item():.4g}, value={vl.item():.4g}, "
                    f"entropy={ent.item():.4g}) -- training diverged, stopping before it corrupts "
                    "the model further"
                )

            optimizer.zero_grad()
            loss.backward()
            grad_norms.append(nn.utils.clip_grad_norm_(model.parameters(), params.max_grad_norm).item())
            optimizer.step()

            with torch.no_grad():
                log_ratio = new_log_probs - mb["log_probs"]
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1) - log_ratio).mean()  # k3 estimator
                clip_frac = ((ratio - 1).abs() > params.clip_eps).float().mean()
            if not torch.isfinite(approx_kl):
                raise FloatingPointError(f"non-finite approx_kl ({approx_kl.item()}) -- training diverged")
            stats["approx_kl"].append(approx_kl.item())
            stats["clip_frac"].append(clip_frac.item())
            stats["policy"].append(pl.item())
            stats["value"].append(vl.item())
            stats["entropy"].append(ent.item())

    out = {f"loss/{k}": float(np.mean(v)) for k, v in stats.items()}
    if use_teacher:
        out["loss/bc_kl_coef"] = bc_kl_coef
    out["diag/grad_norm"] = float(np.mean(grad_norms))
    cols = slice(None) if envs is None else torch.as_tensor(envs, device=buffer.device)
    y, v = buffer.returns[:, cols].flatten(), buffer.values[:, cols].flatten()
    var_y = torch.var(y).item()
    out["loss/explained_var"] = float("nan") if var_y == 0 else 1 - torch.var(y - v).item() / var_y
    model.observe(buffer.obs[:, cols])  # running observation statistics, only now: see RunningNorm
    return out


def seat_gae_lambda(params: list[PPOParams], seat_policy: np.ndarray, device=None) -> float | torch.Tensor:
    """GAE lambda for compute_gae: a float when every policy shares one, else a (N,) tensor
    holding each seat's policy's lambda (compute_gae broadcasts it over the env columns)."""
    lambdas = [p.effective().gae_lambda for p in params]
    if len(set(lambdas)) == 1:
        return lambdas[0]
    return torch.tensor([lambdas[int(p)] for p in seat_policy], dtype=torch.float32, device=device)


def load_teacher(cfg: ExperimentConfig, device):
    """The frozen network ppo.bc_kl_coef pulls the policies toward: run.init_from's, in its own arch."""
    teacher, _, ckpt = load_checkpoint(cfg.run.init_from, device)
    check_engine(ckpt, cfg.run.init_from, cfg.run.allow_engine_mismatch)
    return teacher.requires_grad_(False)


def _resume_from(ckpt_dir: Path, models: list[ActorCritic], optimizers: list, device,
                 allow_engine_mismatch: bool = False, loaded: list | None = None) -> int:
    """Load each policy's latest.pt in place (model + optimizer state). Returns the update to
    resume from (one past the highest `update` recorded), or 0 if no checkpoint exists yet.
    Refuses checkpoints from a different engine unless allow_engine_mismatch. `loaded` (a list)
    receives each policy's checkpoint dict (PBT reads its members from them)."""
    starts = []
    for p, (model, opt) in enumerate(zip(models, optimizers)):
        stem = "latest" if p == 0 else f"latest_p{p}"
        path = ckpt_dir / f"{stem}.pt"
        if not path.exists():
            return 0
        ckpt = torch.load(path, map_location=device, weights_only=False)
        check_engine(ckpt, path, allow_engine_mismatch)
        model.load_state_dict(ckpt["model"])
        if ckpt.get("optimizer") is not None:
            opt.load_state_dict(ckpt["optimizer"])
        starts.append(ckpt["update"] + 1)
        if loaded is not None:
            loaded.append(ckpt)
    return max(starts)


def train(
    cfg: ExperimentConfig,
    run_name: str | None = None,
    *,
    storage: str | None = None,
    trial=None,
    prune: bool = False,
    env_kwargs: dict | None = None,
    log_every: int = 1,
    log_fn: Callable[[str], None] | None = print,
    resume: bool = False,
    study_name: str | None = None,
    user_attrs: dict | None = None,
) -> TrainResult:
    """Train PPO and track the run. See the module docstring.

    storage: Optuna storage URL (default sqlite:///<runs_dir>/optuna.db).
    trial / prune: used by tune.py; a normal run creates its own trial.
    study_name: the study that trial goes in (default experiments.STUDY_NAME, "ppo").
    user_attrs: extra Optuna user attrs for the trial (e.g. where the hyperparameters came from).
    resume: continue runs/<run_name>/checkpoints/latest*.pt instead of starting from scratch
    (model + optimizer state and the update counter, and the self-play ghost pool from
    ghosts/latest.jsonl). Writes append to the same run directory. Opens a new
    Optuna trial either way -- Optuna's ask/tell doesn't support resuming one across restarts.
    env_kwargs: extra SapEnv keyword arguments on top of cfg.env (rewards, penalty, episode
    limits), for the training envs and every evaluation alike.
    """
    if cfg.selfplay.opponent not in ("ghosts", "random"):
        raise ValueError(f"cfg.selfplay.opponent must be 'ghosts' or 'random', not {cfg.selfplay.opponent!r}")
    if cfg.selfplay.sampling not in SAMPLING_MODES:
        raise ValueError(f"cfg.selfplay.sampling must be one of {SAMPLING_MODES}, not {cfg.selfplay.sampling!r}")
    if cfg.selfplay.pfsp_power < 0:
        raise ValueError(f"cfg.selfplay.pfsp_power must be >= 0, not {cfg.selfplay.pfsp_power}")
    cfg.validate()
    require_policy_arch(cfg)
    use_pbt = cfg.pbt.enabled
    if use_pbt:
        pbt.validate(cfg)
    device = get_device()
    torch.manual_seed(cfg.run.seed)
    env_kwargs = {**cfg.env_kwargs(), **(env_kwargs or {})}
    selfplay = cfg.selfplay.opponent == "ghosts"
    n_policies = (pbt.n_members(cfg.pbt) if use_pbt else cfg.selfplay.n_policies) if selfplay else 1

    objective = objective_for(cfg)
    # before the Run opens: a refused benchmark leaves no trial or run dir behind
    bench_pool, bench_header = open_benchmark(cfg, log_fn)

    run_kw = {"study_name": study_name} if study_name else {}
    with Run(cfg, run_name, storage=storage, trial=trial, resume=resume, **run_kw) as run:
        run.set_user_attr("device", str(device))
        run.set_user_attr("objective", objective)
        if bench_header is not None:
            run.set_user_attr("benchmark", cfg.eval.benchmark)
            run.set_user_attr("benchmark_name", bench_header["benchmark"])
        for k, v in (user_attrs or {}).items():
            run.set_user_attr(k, v)
        envs, obs, mask = make_vec_env(cfg.run.n_envs, async_envs=cfg.run.async_envs, seed=cfg.run.seed, **env_kwargs)
        n_states = envs.single_observation_space.shape[0]
        n_actions = int(envs.single_action_space.n)
        models = [build_model(cfg, n_states, n_actions).to(device) for _ in range(n_policies)]
        run.set_user_attr("n_params", param_count(models[0]))
        optimizers = [torch.optim.Adam(m.parameters(), lr=cfg.ppo.lr, eps=1e-5) for m in models]
        policies = PolicySet(models, seat_policies(cfg.run.n_envs, n_policies), optimizers)
        pool, pool_rng = make_pool(cfg.selfplay), random.Random(cfg.run.seed)
        win_rates = WinRateTable(cfg.selfplay.pfsp_ema)  # PFSP: per (policy, source, round bucket)
        buffer = RolloutBuffer(cfg.ppo.n_steps, cfg.run.n_envs, n_states, n_actions, device)
        tracker = EpisodeTracker(cfg.run.n_envs)
        ckpt_dir = run.dir / "checkpoints"
        # Per-policy hyperparameters: all cfg.ppo / cfg.selfplay unless PBT gives members their own.
        ppo_params: list[PPOParams] = [cfg.ppo] * n_policies
        opponent_overrides: dict[int, dict] = {}  # push_opponents per_policy (history_prob, sources)

        def push() -> None:
            push_opponents(envs, policies.seat_policy, pool, cfg.selfplay, win_rates, per_policy=opponent_overrides)

        # PBT (selfplay/pbt.py): one Member per policy, its genes feeding ppo_params / the overrides
        members = pbt.init_members(cfg) if use_pbt else []
        leader = 0  # the best main member at the last PBT step; the exploiter trains against it

        def apply_members() -> None:
            for m in members:
                ppo_params[m.index] = m.ppo_params(cfg.ppo)
                pbt.apply_genes(m, optimizers[m.index])
                over = {"history_prob": m.history_prob(cfg.selfplay.ghost_history_prob)}
                if m.exploiter:
                    over["sources"] = {leader}
                opponent_overrides[m.index] = over

        loaded: list[dict] = []
        start_update = _resume_from(ckpt_dir, models, optimizers, device, cfg.run.allow_engine_mismatch,
                                    loaded) if resume else 0
        if use_pbt and start_update:
            if all("pbt" in c for c in loaded):
                members = [pbt.Member.from_dict(c["pbt"]) for c in loaded]
                leader = int(loaded[0].get("pbt_leader", 0))
            elif log_fn:
                log_fn("warning: the checkpoints hold no PBT members; starting from fresh genes")
        apply_members()  # after the optimizer state is loaded: it carries the old lr
        if start_update:
            run.set_user_attr("resumed_from_update", start_update)
        elif cfg.run.init_from:  # warm start: weights only, fresh optimizer, update 0
            load_weights(cfg.run.init_from, models, device, cfg.run.allow_engine_mismatch)
            run.set_user_attr("init_from", cfg.run.init_from)
            if log_fn:
                log_fn(f"weights from {cfg.run.init_from}")
        teacher = None
        if cfg.ppo.bc_kl_coef_at(start_update) > 0:  # on resume too, unless it has already decayed
            teacher = load_teacher(cfg, device)
            if log_fn:
                log_fn(f"KL penalty toward {cfg.run.init_from}: coefficient {cfg.ppo.bc_kl_coef_at(start_update):.3g}, "
                       f"0 from update {cfg.ppo.bc_kl_updates}")
        ghost_dir = run.dir / "ghosts"
        if selfplay:
            restored = _restore_pool(pool, ghost_dir / "latest.jsonl", cfg, pool_rng, resumed=bool(start_update))
            if log_fn and restored:
                log_fn(restored)
            if start_update and (ghost_dir / PFSP_FILE).exists():
                win_rates = WinRateTable.load(ghost_dir / PFSP_FILE, ema=cfg.selfplay.pfsp_ema)
            if len(pool):
                push()

        def save_pool(update: int | None = None) -> None:
            if not selfplay or not len(pool):
                return
            meta = {"run": run.name, "update": done}
            pool.save(ghost_dir / "latest.jsonl", **meta)
            win_rates.save(ghost_dir / PFSP_FILE)
            if update is not None:
                pool.save(ghost_dir / f"update_{update:04d}.jsonl", **meta)
        # Last update whose PPO step finished, i.e. what the weights reflect. Checkpoints record
        # this, not the loop index: an update interrupted mid-rollout must be redone on resume.
        done = start_update - 1

        def save(name: str, p: int, **extra) -> None:
            stem = name if p == 0 else f"{name}_p{p}"
            if members:
                extra = {**extra, "pbt": members[p].to_dict(), "pbt_leader": leader}
            save_checkpoint(ckpt_dir / f"{stem}.pt", models[p], optimizers[p], cfg, done, run=run.name, policy=p, **extra)

        def pbt_interval(update: int) -> dict[str, float]:
            """Score the members, exploit/explore, log pbt.jsonl, and save so weights and genes match."""
            nonlocal leader
            scores = pbt.population_fitness(models, members, cfg, bench_pool, env_kwargs)
            events = pbt.pbt_step(members, scores["fitness"], models, optimizers, update, cfg)
            leader = scores["leader"]
            apply_members()
            if len(pool):
                push()
            row = {"update": update, "leader": leader, "fitness": scores["parts"], "events": events,
                   "members": [m.to_dict() for m in members]}
            with open(run.dir / PBT_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            for p in range(n_policies):
                save("latest", p)
            save_pool()
            return pbt_metrics(members, scores, events)

        if log_fn:
            mode = f"self-play, {n_policies} polic{'y' if n_policies == 1 else 'ies'}" if selfplay else "vs random teams"
            resume_note = f", resuming from update {start_update}" if start_update else ""
            log_fn(f"run '{run.name}' -> {run.dir}  (trial #{run.trial.number}, {device}, {mode}{resume_note})")
        try:
            for update in range(start_update, cfg.run.n_updates):
                t0 = time.time()
                obs, mask, last_value = collect_rollout(envs, policies, buffer, obs, mask, device, tracker,
                                                         gamma=cfg.ppo.gamma, gamma_mode=cfg.ppo.gamma_mode)
                if cfg.run.log_rollouts_every and update % cfg.run.log_rollouts_every == 0:
                    from .analysis.datasets import save_rollout  # lazy: keeps `python -m agents.ppo.datasets` clean
                    save_rollout(buffer, policies.seat_policy, run.dir / "rollouts" / f"update_{update:04d}.npz",
                                 update=update, run=run.name)
                episodes, battles, rounds = tracker.pop(), tracker.pop_battles(), tracker.pop_rounds()
                if selfplay:  # this rollout's teams become the next rollout's opponents
                    win_rates.update_battles(battles, policies.seat_policy)  # before the push: PFSP uses them
                    harvest(envs, policies.seat_policy, pool, pool_rng)
                    push()
                buffer.advantages, buffer.returns = compute_gae(
                    buffer.rewards, buffer.values, buffer.dones, last_value, buffer.gammas,
                    seat_gae_lambda(ppo_params, policies.seat_policy, device),
                )

                metrics: dict[str, float] = {}
                bc_kl_coef = cfg.ppo.bc_kl_coef_at(update)
                if not bc_kl_coef:
                    teacher = None  # decayed: free its memory
                for p in range(n_policies):
                    pre = "" if p == 0 else f"p{p}/"
                    seats = None if n_policies == 1 else policies.seats(p)
                    losses = ppo_update(models[p], optimizers[p], buffer, ppo_params[p], envs=seats,
                                        teacher=teacher, bc_kl_coef=bc_kl_coef)
                    metrics.update({k.replace("/", f"/{pre}", 1): v for k, v in losses.items()})
                    mine = [e for e in episodes if policies.seat_policy[e.env] == p]
                    metrics.update(summarize_episodes(mine, prefix=f"train/{pre}"))
                    my_rounds = [r for r in rounds if policies.seat_policy[r.env] == p]
                    metrics.update(summarize_rounds([r.shop_actions for r in my_rounds],
                                                    [r.forced for r in my_rounds], prefix=f"train/{pre}"))
                done = update
                metrics["perf/sps"] = cfg.batch_size / (time.time() - t0)
                if use_pbt and (update + 1) % cfg.pbt.interval == 0:
                    metrics.update(pbt_interval(update))
                if selfplay:
                    metrics["ghosts/pool_size"] = float(len(pool))
                    if battles:
                        metrics["ghosts/random_frac"] = random_opponent_fraction([b.source for b in battles])
                    entropy = pfsp_entropy(pool, win_rates, n_policies, cfg.selfplay)
                    if np.isfinite(entropy):
                        metrics["ghosts/pfsp_entropy"] = entropy

                last = update == cfg.run.n_updates - 1
                if cfg.eval.every and ((update + 1) % cfg.eval.every == 0 or last):
                    for p in range(n_policies):
                        metrics.update(network_diagnostics(models[p], buffer.obs[:, policies.seats(p)],
                                                           prefix="diag/" if p == 0 else f"diag/p{p}/"))
                    ev, sp_metrics = run_evals(models, cfg, update, run.dir / "replays", bench_pool=bench_pool,
                                               pool=pool if selfplay else None, env_kwargs=env_kwargs)
                    metrics.update({**ev, **sp_metrics})
                    save_pool(update)
                    for p in range(n_policies):
                        save("latest", p)
                    if run.report(update, ev[objective], prune=prune):
                        save("best", 0, **ev)
                        for p in range(1, n_policies):
                            save("best", p)
                if cfg.run.checkpoint_every and (update + 1) % cfg.run.checkpoint_every == 0:
                    for p in range(n_policies):
                        save(f"update_{update:04d}", p)
                    prune_checkpoints(ckpt_dir, keep=cfg.run.keep_checkpoints)

                run.log(update, metrics)
                if log_fn and (update % log_every == 0 or objective in metrics or "pbt/leader" in metrics):
                    log_fn(_progress_line(update, metrics))
        finally:
            try:
                envs.close()  # can raise if workers already died (e.g. SIGTERM'd)
            finally:
                if done >= start_update:  # whatever happened, keep the latest weights
                    for p in range(n_policies):
                        save("latest", p)
                    save_pool()

    final = float(np.mean(run.reported[-FINAL_EVALS:])) if run.reported else None
    return TrainResult(run.name, run.dir, run.best_value, models[0], models, final)


PBT_LOG = "pbt.jsonl"  # runs/<run>/pbt.jsonl: one row per PBT step


def pbt_metrics(members: list[pbt.Member], scores: dict, events: list[dict]) -> dict[str, float]:
    """pbt/p{i}/* (fitness and its parts, genes, parent), pbt/leader and pbt/exploits."""
    out = {"pbt/leader": float(scores["leader"]),
           "pbt/exploits": float(sum(e["event"] == "exploit" for e in events))}
    for m in members:
        pre = f"pbt/p{m.index}/"
        for k, v in scores["parts"][m.index].items():
            if v is not None:
                out[pre + k] = float(v)
        out.update({pre + g: float(v) for g, v in m.genes.items()})
        out[pre + "parent"] = float(m.parent)
    return out


def open_benchmark(cfg: ExperimentConfig, log_fn=None) -> tuple[GhostPool | None, dict | None]:
    """cfg.eval.benchmark's (pool, header), or (None, None) without one, with a warning if the run will
    evaluate anyway: random teams are then all it is ranked by."""
    # lazy: keeps `python -m agents.ppo.benchmark` from being imported twice (agents/ppo/__init__ imports train)
    from .evaluation.benchmark import load_benchmark

    if cfg.eval.benchmark:
        return load_benchmark(cfg.eval.benchmark)
    if cfg.eval.every or cfg.pbt.enabled:
        msg = (f"no benchmark set (eval.benchmark): ranking the run by {LEGACY_OBJECTIVE} "
               "vs random teams, which saturates; see benchmarks/README.md")
        warnings.warn(msg, UserWarning, stacklevel=3)
        if log_fn:
            log_fn(f"warning: {msg}")
    return None, None


def run_evals(
    models: list[ActorCritic], cfg: ExperimentConfig, update: int, replay_dir: Path, *,
    bench_pool: GhostPool | None = None, pool: GhostPool | None = None, env_kwargs: dict | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """One evaluation of policy 0, every game saved under replay_dir: vs random teams, vs the benchmark
    (bench_pool) and, with self-play (pool), selfplay_evals. Returns (the metrics objective_for(cfg) is
    among: eval/*, eval/bench/*; the self-play ones). cfg.eval.benchmark_only: only the benchmark games."""
    from .evaluation.benchmark import evaluate_benchmark  # lazy, as in open_benchmark

    name = f"update_{update:04d}.jsonl"
    ev: dict[str, float] = {}
    if not cfg.eval.benchmark_only:
        records = evaluate(models[0], cfg.eval.episodes, seed=cfg.run.seed, greedy=cfg.eval.greedy, env_kwargs=env_kwargs)
        save_replays(records, replay_dir / name)
        ev.update(summarize_records(records))
    if bench_pool is not None:
        bench, bench_records = evaluate_benchmark(
            models[0], bench_pool, cfg.eval.episodes, greedy=cfg.eval.greedy, env_kwargs=env_kwargs)
        save_replays(bench_records, replay_dir / "bench" / name)
        ev.update(bench)
    if pool is None or cfg.eval.benchmark_only:
        return ev, {}
    sp_metrics, sp_records = selfplay_evals(models, pool, cfg, env_kwargs)
    for kind, recs in sp_records.items():
        save_replays(recs, replay_dir / kind / name)
    return ev, sp_metrics


def selfplay_evals(
    models: list[ActorCritic], pool: GhostPool, cfg: ExperimentConfig, env_kwargs: dict | None = None,
) -> tuple[dict[str, float], dict[str, list]]:
    """Policy 0 against the live ghost pool (only the ghosts it trains against), against the frozen
    imports alone if there are any (a fixed yardstick across runs), and with 2+ policies against
    policy 1's own freshly played ghosts.

    Returns (metrics, {kind: records}) with kind "vs_ghosts", "vs_imported", "h2h_p0_vs_p1"; the
    records are saved as replays/<kind>/update_XXXX.jsonl (no frames, to keep them small)."""
    env_kwargs = env_kwargs or {}
    kw = dict(seed=cfg.run.seed, greedy=cfg.eval.greedy, record_frames=False)
    sources = opponent_sources(0, len(models), cfg.selfplay.opponents)
    records = {"vs_ghosts": evaluate(
        models[0], cfg.eval.episodes, env_kwargs={**env_kwargs, "opponent_fn": GhostOpponent(pool, sources)}, **kw,
    )}
    if pool.count("frozen"):
        records["vs_imported"] = evaluate(
            models[0], cfg.eval.episodes,
            env_kwargs={**env_kwargs, "opponent_fn": GhostOpponent(pool, {IMPORTED_SOURCE}, frozen_prob=1.0)}, **kw,
        )
    if len(models) > 1:
        records["h2h_p0_vs_p1"] = head_to_head(models[0], models[1], cfg.eval.episodes, env_kwargs=env_kwargs, **kw)
    out: dict[str, float] = {}
    for kind, recs in records.items():
        out.update(summarize_records(recs, prefix=f"eval/{kind}/"))
    return out, records


def _restore_pool(pool: GhostPool, saved: Path, cfg: ExperimentConfig, rng: random.Random, resumed: bool) -> str:
    """Fill a fresh pool before the first rollout. On resume: the run's own saved pool (frozen
    imports included). Otherwise: cfg.selfplay.ghosts_from as frozen ghosts. Returns a log line ("" if none).
    Either way the saved engine stamp is checked (cfg.run.allow_engine_mismatch)."""
    if resumed and saved.exists():
        header, ghosts = GhostPool.read(saved)
        check_engine(header, saved, cfg.run.allow_engine_mismatch)
        n = pool.restore(ghosts)
        return f"restored {n} ghosts from {saved}"
    if cfg.selfplay.ghosts_from:
        n = import_ghosts(pool, cfg.selfplay.ghosts_from, rng, cfg.run.allow_engine_mismatch)
        return f"imported {n} frozen ghosts from {', '.join(cfg.selfplay.ghosts_from)}"
    return ""


def _progress_line(update: int, m: dict) -> str:
    parts = [f"update {update:4d}"]
    if "train/episodes" in m:
        parts.append(
            f"{int(m['train/episodes'])} eps, ret {m['train/ret']:.2f}, win {m['train/win_rate']:.0%}, "
            f"wins {m['train/wins']:.1f}, len {m['train/length']:.0f}"
        )
    if "loss/entropy" in m:  # PPO
        parts.append(f"ent {m['loss/entropy']:.2f}, kl {m['loss/approx_kl']:.1e}, {m['perf/sps']:.0f} sps")
    else:  # agents/dqn; no dqn/loss until learning starts
        parts.append(f"eps {m['dqn/epsilon']:.2f}, loss {m.get('dqn/loss', float('nan')):.3f}, {m['perf/sps']:.0f} sps")
    if "ghosts/pool_size" in m:
        parts.append(f"ghosts {m['ghosts/pool_size']:.0f}")
    if "eval/win_rate" in m:
        parts.append(
            f"EVAL win {m['eval/win_rate']:.0%} battles {m['eval/battle_win_rate']:.0%} "
            f"wins {m['eval/wins']:.1f} rounds {m['eval/rounds']:.1f}"
        )
    if BENCH_OBJECTIVE in m:
        parts.append(f"BENCH win {m[BENCH_OBJECTIVE]:.0%} battles {m['eval/bench/battle_win_rate']:.0%}")
    if "eval/vs_ghosts/win_rate" in m:
        parts.append(f"vs ghosts: battles {m['eval/vs_ghosts/battle_win_rate']:.0%}")
    if "eval/vs_imported/win_rate" in m:
        parts.append(f"vs imported: battles {m['eval/vs_imported/battle_win_rate']:.0%}")
    if "eval/h2h_p0_vs_p1/win_rate" in m:
        parts.append(f"p0 vs p1: battles {m['eval/h2h_p0_vs_p1/battle_win_rate']:.0%}")
    if "pbt/leader" in m:
        parts.append(f"PBT leader p{int(m['pbt/leader'])}, {int(m['pbt/exploits'])} replaced")
    return " | ".join(parts)

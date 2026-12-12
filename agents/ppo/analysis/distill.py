"""Policy distillation: move what a trained policy knows into a new network (another size or
architecture), or clone a scripted bot into one, then fine-tune it with PPO.

    python -m agents.ppo.distill --teacher runs/final/checkpoints/best.pt --name student --hidden 512 256
    python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name student-ppo \
        run.init_from=runs/student/checkpoints/best.pt --resume
    python -m agents.ppo.distill --teacher bot:greedy --name bc-greedy --hidden 2048 1024 512
    python -m agents.ppo.distill --teacher bot:search --name bc-search --hidden 2048 1024 512 --beam 4

With a checkpoint as teacher, the student learns to match the teacher's full masked action
distribution (KL(teacher || student)) and its value estimate (MSE). States come from
  * live games (default), played by a mix of teacher and student: each step is the teacher's with
    probability beta, which decays linearly from --beta to 0 (DAgger). The student then also sees
    the states its own mistakes lead to, and the teacher labels them;
  * or logged rollouts (--from-rollouts runs/X, needs training with --log-rollouts-every): no
    games are played, the teacher relabels the stored states.

With a scripted bot as teacher (`bot:` + a name from agents/baselines/registry.py; cloning.py) there
are no probabilities and no V(s) to match, so the student learns the bot's action (cross-entropy on
the masked logits) and the Monte-Carlo return of the bot's own games (MSE), discounted with ppo.gamma
and ppo.gamma_mode. States come from live games only: logged rollouts hold no game to ask the bot
about. The bot labels every state, and --beta is the chance that it plays a whole *game*: a return is a
target only if the teacher played the game to its end. `bot:search` is slow, about a plan per state
once the student plays; its search is therefore smaller here than elsewhere (BOT_DEFAULTS).

Opponents are random teams, or with --ghosts-from the saved ghost pools of earlier runs.

The output is an ordinary run: runs/<name>/ with metrics.jsonl, TensorBoard, replays of eval games
and checkpoints (best.pt by eval/battle_win_rate), tracked as a trial in the Optuna study "distill".
Logged: distill/kl (a bot: distill/ce), distill/value_mse, distill/agree (student argmax == teacher
argmax), distill/beta, with a bot also distill/teacher_share and distill/value_samples, plus the
usual eval/* of the student; eval/teacher_battle_win_rate once at the start for reference.
"""

import argparse
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from agents.baselines.labels import BotLabels
from agents.baselines.registry import BOTS, add_search_options, make_bot, search_options
from sap.ghosts import GhostOpponent, GhostPool

from ..core.checkpoints import load_checkpoint, save_checkpoint
from ..config import GAMMA_MODES, ExperimentConfig, PPOParams, RunConfig, get_device
from .cloning import BotGames, ValueBuffer, cloning_loss
from .datasets import load_rollouts
from ..core.envs import make_vec_env
from ..evaluation.evaluate import evaluate, save_replays, summarize_records
from ..experiments import Run
from ..core.losses import masked_kl
from ..core.network import build_model, require_policy_arch
from ..selfplay.pool import import_ghosts
from ..train import LEGACY_OBJECTIVE as OBJECTIVE, TrainResult  # vs random teams

STUDY = "distill"

# Constructor arguments a bot teacher gets unless told otherwise. `search` re-plans on almost every
# state once the student plays, so it searches less here than as a player (docs/training.md has the
# measured speeds).
BOT_DEFAULTS: dict[str, dict] = {"search": {"beam": 4, "k_ghosts": 16}}
VALUE_BUFFER = 20_000  # (state, return) samples kept from the bot's finished games


def bot_name(teacher: str | Path) -> str | None:
    """"greedy" for the teacher "bot:greedy", None for a checkpoint path."""
    return str(teacher)[len("bot:"):] if str(teacher).startswith("bot:") else None


def distill_loss(student, teacher, obs: torch.Tensor, mask: torch.Tensor, value_coef: float = 0.5):
    """(loss, stats): KL(teacher || student) over legal actions + value_coef * MSE(V_student, V_teacher)."""
    with torch.no_grad():
        t_dist, t_value = teacher.distribution(obs, mask)
        t_logp = t_dist.logits  # normalised log-probs
    s_dist, s_value = student.distribution(obs, mask)
    s_logp = s_dist.logits
    kl = masked_kl(t_logp, s_logp, mask)
    vl = (s_value - t_value).pow(2).mean()
    agree = (s_logp.argmax(-1) == t_logp.argmax(-1)).float().mean()
    return kl + value_coef * vl, {"distill/kl": kl.item(), "distill/value_mse": vl.item(), "distill/agree": agree.item()}


@torch.no_grad()
def collect_states(envs, obs, mask, teacher, student, n_steps: int, beta: float, device, rng: np.random.Generator):
    """Play n_steps in every env, each step by the teacher w.p. beta else the student. Returns
    (obs (n_steps*N, S), masks, next obs, next mask)."""
    obs_buf, mask_buf = [], []
    for _ in range(n_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)
        obs_buf.append(obs_t)
        mask_buf.append(mask_t)
        a_teacher, _, _ = teacher.act(obs_t, mask_t)
        a_student, _, _ = student.act(obs_t, mask_t)
        use_teacher = torch.as_tensor(rng.random(len(obs)) < beta, device=device)
        action = torch.where(use_teacher, a_teacher, a_student)
        obs, _, _, _, info = envs.step(action.cpu().numpy())
        mask = info["action_mask"]
    return torch.cat(obs_buf), torch.cat(mask_buf), obs, mask


def distill(
    teacher_path: str | Path,
    cfg: ExperimentConfig,
    run_name: str | None = None,
    *,
    iters: int = 100,
    beta: float = 1.0,
    value_coef: float = 0.5,
    from_rollouts: str | Path | None = None,
    bot_options: dict | None = None,
    value_buffer: int = VALUE_BUFFER,
    log_fn=print,
) -> TrainResult:
    """Train a `cfg.run.arch` / `cfg.run.hidden` student from a teacher: a checkpoint, or a scripted bot
    ("bot:greedy"). See the module docstring.
    cfg supplies the student network, lr, n_envs, n_steps (states per env per iteration), n_epochs,
    minibatch_size, eval_every / eval_episodes, ghosts_from and runs_dir.
    Bot teachers only: cfg's gamma and gamma_mode discount the value targets, bot_options are the bot's
    constructor arguments (on top of BOT_DEFAULTS), value_buffer is how many value samples are kept."""
    bot = bot_name(teacher_path)
    if bot and from_rollouts:
        raise ValueError("from_rollouts needs a checkpoint teacher: logged rollouts hold observations, "
                         "not the games a bot would have to look at")
    if bot_options and not bot:
        raise ValueError(f"bot_options need a bot teacher, not {teacher_path}")
    require_policy_arch(cfg)  # the student; a DQN checkpoint is fine as the teacher
    device = get_device()
    torch.manual_seed(cfg.run.seed)
    if bot:
        bot_options = {**BOT_DEFAULTS.get(bot, {}), **(bot_options or {})}
        teacher = make_bot(bot, **bot_options)  # for the evaluation; each env worker makes its own
    else:
        teacher, _, _ = load_checkpoint(teacher_path, device)
        teacher.eval()
    rng = np.random.default_rng(cfg.run.seed)
    cfg = cfg.with_flat(n_updates=iters)

    pool = None
    if cfg.selfplay.ghosts_from:
        pool = GhostPool(cfg.selfplay.ghost_recent, cfg.selfplay.ghost_history)
        import_ghosts(pool, cfg.selfplay.ghosts_from, random.Random(cfg.run.seed), cfg.run.allow_engine_mismatch)
    eval_kwargs = {**cfg.env_kwargs(), **({"opponent_fn": GhostOpponent(pool, frozen_prob=1.0)} if pool else {})}

    rollouts = None
    if from_rollouts:
        rollouts = load_rollouts(from_rollouts)
        r_obs = torch.as_tensor(rollouts["obs"].reshape(-1, rollouts["obs"].shape[-1]).astype(np.float32))
        r_mask = torch.as_tensor(rollouts["masks"].reshape(-1, rollouts["masks"].shape[-1]))

    with Run(cfg, run_name, study_name=STUDY) as run:
        run.set_user_attr("teacher", str(teacher_path))
        if bot:
            run.set_user_attr("teacher_options", {k: str(v) if isinstance(v, Path) else v for k, v in bot_options.items()})
        run.set_user_attr("states", f"rollouts:{from_rollouts}" if from_rollouts else "dagger")
        envs = None
        if rollouts is None:
            envs, obs, mask = make_vec_env(cfg.run.n_envs, async_envs=cfg.run.async_envs, seed=cfg.run.seed,
                                           wrappers=[partial(BotLabels, bot=bot, options=bot_options)] if bot else (),
                                           **cfg.env_kwargs())
            if pool is not None:
                envs.set_attr("opponent_fn", [GhostOpponent(pool, frozen_prob=1.0) for _ in range(cfg.run.n_envs)])
            n_states, n_actions = envs.single_observation_space.shape[0], int(envs.single_action_space.n)
        else:
            n_states, n_actions = r_obs.shape[1], r_mask.shape[1]
        student = build_model(cfg, n_states, n_actions).to(device)
        opt = torch.optim.Adam(student.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        ckpt_dir = run.dir / "checkpoints"
        if bot:
            values = ValueBuffer(value_buffer, n_states, rng)
            games = BotGames(envs, obs, mask, values, rng, gamma=cfg.ppo.gamma, gamma_mode=cfg.ppo.gamma_mode)

        first_metrics: dict[str, float] = {}
        if cfg.eval.episodes:
            t_ev = summarize_records(evaluate(teacher, cfg.eval.episodes, seed=cfg.run.seed, greedy=cfg.eval.greedy,
                                              env_kwargs=eval_kwargs, record_frames=False))
            run.set_user_attr("teacher_eval", t_ev.get(OBJECTIVE))
            first_metrics = {"eval/teacher_battle_win_rate": t_ev[OBJECTIVE]}
            if log_fn:
                log_fn(f"teacher {teacher_path}: eval battle win rate {t_ev[OBJECTIVE]:.0%}")
        if log_fn:
            n_t = "a scripted bot" if bot else f"{sum(p.numel() for p in teacher.parameters()):,}"
            n_s = sum(p.numel() for p in student.parameters())
            log_fn(f"distilling into {cfg.run.arch} {cfg.run.hidden} ({n_s:,} params; teacher {n_t}) -> {run.dir}")

        it = -1
        try:
            for it in range(iters):
                b = beta * (1 - it / max(1, iters - 1)) if iters > 1 else beta
                if bot:
                    s_obs, s_mask, s_labels, teacher_share = games.collect(student, cfg.ppo.n_steps, b, device)
                elif rollouts is None:
                    s_obs, s_mask, obs, mask = collect_states(envs, obs, mask, teacher, student, cfg.ppo.n_steps, b, device, rng)
                else:
                    idx = torch.as_tensor(rng.choice(len(r_obs), size=min(len(r_obs), cfg.batch_size), replace=False))
                    s_obs, s_mask = r_obs[idx].to(device), r_mask[idx].to(device)
                student.observe(s_obs)
                stats: dict[str, list[float]] = {}
                for _ in range(cfg.ppo.n_epochs):
                    perm = torch.randperm(len(s_obs), device=device)
                    for start in range(0, len(s_obs), cfg.ppo.minibatch_size):
                        mb = perm[start:start + cfg.ppo.minibatch_size]
                        if bot:
                            loss, st = cloning_loss(student, s_obs[mb], s_mask[mb], s_labels[mb],
                                                    values.sample(len(mb), device), value_coef)
                        else:
                            loss, st = distill_loss(student, teacher, s_obs[mb], s_mask[mb], value_coef)
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.ppo.max_grad_norm)
                        opt.step()
                        for k, v in st.items():
                            stats.setdefault(k, []).append(v)
                metrics = {k: float(np.mean(v)) for k, v in stats.items()}
                metrics["distill/beta"] = b
                if bot:
                    metrics["distill/teacher_share"] = teacher_share
                    metrics["distill/value_samples"] = float(len(values))
                if it == 0:
                    metrics.update(first_metrics)

                last = it == iters - 1
                if cfg.eval.every and cfg.eval.episodes and ((it + 1) % cfg.eval.every == 0 or last):
                    records = evaluate(student, cfg.eval.episodes, seed=cfg.run.seed, greedy=cfg.eval.greedy, env_kwargs=eval_kwargs)
                    save_replays(records, run.dir / "replays" / f"update_{it:04d}.jsonl")
                    ev = summarize_records(records)
                    metrics.update(ev)
                    save_checkpoint(ckpt_dir / "latest.pt", student, opt, cfg, it, run=run.name, teacher=str(teacher_path))
                    if run.report(it, ev[OBJECTIVE]):
                        save_checkpoint(ckpt_dir / "best.pt", student, opt, cfg, it, run=run.name, teacher=str(teacher_path), **ev)
                run.log(it, metrics)
                if log_fn:
                    fit = f"ce {metrics['distill/ce']:.4f}" if bot else f"kl {metrics['distill/kl']:.4f}"
                    value_mse = metrics.get("distill/value_mse", float("nan"))  # a bot: none until a game of its own ends
                    line = (f"iter {it:4d} | {fit} | agree {metrics['distill/agree']:.0%} | "
                            f"value mse {value_mse:.4f} | beta {b:.2f}")
                    if OBJECTIVE in metrics:
                        line += f" | EVAL battles {metrics[OBJECTIVE]:.0%}"
                    log_fn(line)
        finally:
            if envs is not None:
                envs.close()
            if it >= 0:
                save_checkpoint(ckpt_dir / "latest.pt", student, opt, cfg, it, run=run.name, teacher=str(teacher_path))
    return TrainResult(run.name, run.dir, run.best_value, student, [student])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="teacher checkpoint (.pt), or bot:<name> (bot:greedy, bot:search, ...)")
    ap.add_argument("--name", default=None, help="run name (-> runs/<name>/)")
    ap.add_argument("--arch", default="mlp")
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256], help="student trunk sizes")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--beta", type=float, default=1.0, help="initial chance a step (a bot: a game) is the teacher's (decays to 0)")
    ap.add_argument("--from-rollouts", metavar="RUN", help="relabel a run's logged rollouts instead of playing (checkpoint teachers only)")
    ap.add_argument("--ghosts-from", action="append", default=[], metavar="RUN|FILE", help="opponents: saved ghost pools")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=PPOParams.gamma,
                    help="discount of a bot's returns; use the fine-tuning run's ppo.gamma")
    ap.add_argument("--gamma-mode", choices=GAMMA_MODES, default=PPOParams.gamma_mode, help="... and its ppo.gamma_mode")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--n-epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-dir", default=RunConfig.runs_dir)
    add_search_options(ap, **BOT_DEFAULTS["search"])
    args = ap.parse_args(argv)
    bot = bot_name(args.teacher)
    if bot is not None and bot not in BOTS:
        ap.error(f"--teacher: unknown bot {bot!r}; choose from {sorted(BOTS)}")
    if bot and args.from_rollouts:
        ap.error("--from-rollouts needs a checkpoint teacher: logged rollouts hold no game to ask a bot about")
    bot_options = search_options(ap, args, bot, "--teacher bot:search")
    cfg = ExperimentConfig.from_flat(
        arch=args.arch, hidden=tuple(args.hidden), lr=args.lr, n_envs=args.n_envs, n_steps=args.n_steps,
        n_epochs=args.n_epochs, minibatch_size=args.minibatch_size, eval_every=args.eval_every,
        eval_episodes=args.eval_episodes, seed=args.seed, runs_dir=args.runs_dir, ghosts_from=tuple(args.ghosts_from),
        gamma=args.gamma, gamma_mode=args.gamma_mode,
    )
    result = distill(args.teacher, cfg, args.name, iters=args.iters, beta=args.beta, value_coef=args.value_coef,
                     from_rollouts=args.from_rollouts, bot_options=bot_options)
    config = "bc-finetune" if bot else "baseline-selfplay"
    print(f"done: {result.run_name} -> {result.run_dir}  (best eval battle win rate: {result.best_objective})\n"
          f"fine-tune with: python -m agents.ppo.run --config configs/experiments/{config}.yaml "
          f"--name {result.run_name}-ppo run.init_from={(result.run_dir / 'checkpoints' / 'best.pt').as_posix()} --resume")


if __name__ == "__main__":  # async envs spawn subprocesses
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; latest checkpoint saved", file=sys.stderr)
        sys.exit(130)

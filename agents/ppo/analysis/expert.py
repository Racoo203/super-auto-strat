"""Expert iteration: a search guided by the network teaches the network, over and over.

    python -m agents.ppo.expert --init-from runs/bc-search/checkpoints/best.pt --name exit \\
        --benchmark benchmarks/bench-v1.jsonl --resume
    python -m agents.ppo.expert --name exit-scratch --hidden 512 256 --benchmark benchmarks/bench-v1.jsonl

The expert is the one-turn search bot with the current policy as its action prior and the value head as a
second opinion on its end states (guided_search.py). It plays better than the policy alone; the policy learns
to pick its actions without searching, and a better policy makes a better search. Per iteration:

  1. play ppo.n_steps steps in every env. The search labels every state with its action. It plays a game itself
     with probability --beta, else the policy does, which leads to the states the policy's own mistakes cause;
  2. train (cloning.fit, as distill.py does for a bot teacher): cross-entropy of the policy to the search's
     actions, MSE of the value head to Monte-Carlo returns;
  3. send the new weights to the env workers: from here on the search is guided by the updated network. Its value
     head counts only once it has had --value-warmup samples to learn from, because a bad V is worse than none;
  4. evaluate the raw policy and the search guided by that same policy on the same games (fixed seeds, against
     --benchmark, else random teams) and log both and their gap (exit/*, docs/metrics.md);
  5. stop once the gap in battles won has been below --tolerance for --patience iterations in a row: the search
     then adds nothing the policy doesn't know. --iters is the most iterations in any case.

Value targets come only from finished games the search played alone, as in cloning: they say what the
expert's play is worth, which is what the search wants to know about its end states. That is why --beta is
constant and above 0 here, where distill lets it fall to 0. A long game can span a weight update, so a return may
mix two neighbouring experts.

The search runs inside the env workers, each with a CPU copy of the network and one torch thread. New weights
travel as NumPy arrays through envs.call("set_network"); the workers then label their current states again, so
every label of an iteration comes from one network.

The output is an ordinary run (study "expert"): runs/<name>/ with metrics.jsonl, TensorBoard, replays and
checkpoints: latest.pt every iteration, best.pt by the raw policy's objective (game win rate on the benchmark),
update_XXXX.pt every --checkpoint-every iterations for a league. They load like any PPO checkpoint. --resume
continues from latest.pt: network, optimizer, the gaps so far, the best objective and whether the value head
already guides the search. The value samples are not saved: until a search game ends again, only the policy is trained.
"""

import argparse
import copy
import random
import signal
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from agents.baselines.labels import BotLabels
from agents.baselines.registry import add_search_options, search_options
from sap.env.actions import ACTIONS
from sap.env.observation import OBS_SIZE
from sap.ghosts import GhostOpponent

from ..cli.run import _raise_keyboard_interrupt, checkpoint_network
from ..config import GAMMA_MODES, ExperimentConfig, PPOParams, RunConfig, get_device
from ..core.checkpoints import load_weights, prune_checkpoints, save_checkpoint
from ..core.envs import make_vec_env
from ..core.network import build_model, require_policy_arch
from ..evaluation.benchmark import BENCH_SEED
from ..evaluation.evaluate import EpisodeRecord, evaluate, load_replays, save_replays, summarize_records
from ..experiments import ConfigMismatchError, Run, check_resume_config
from ..selfplay.pool import import_ghosts, make_pool
from ..train import TrainResult, _resume_from, objective_for, open_benchmark, run_evals
from .cloning import BotGames, ValueBuffer, cloning_loss, fit
from .guided_search import GuidedSearchBot

STUDY = "expert"
SEARCH_DEFAULTS = {"beam": 4, "k_ghosts": 16}  # the teacher's search, as for a cloned search bot (distill.py)
MAY_CHANGE = ("tolerance", "patience")  # ExpertParams a resumed run may change


@dataclass
class ExpertParams:
    """What expert iteration adds to an ExperimentConfig."""

    beta: float = 0.5            # chance that a game is played by the search
    value_coef: float = 0.5      # weight of the value loss
    value_buffer: int = 20_000   # newest (state, return) samples kept
    # --- how the network guides the search (guided_search.py) ---
    prior_weight: float = 1.0
    value_weight: float = 0.2
    explore: float = 0.05
    value_clip: float = 1.0
    value_warmup: int = 10_000   # value samples collected before V guides the search (0 = from the start)
    # --- when to stop ---
    search_episodes: int = 50    # games per evaluation of the guided search; the first of the raw policy's
    tolerance: float = 0.02      # a gap in battles won below this counts as closed ...
    patience: int = 3            # ... after this many iterations in a row

    def validate(self, cfg: ExperimentConfig) -> None:
        if not 0 < self.beta <= 1:
            raise ValueError(f"beta must be in (0, 1], got {self.beta}: without games of the search there are no value targets")
        if not 0 <= self.value_warmup <= self.value_buffer:
            raise ValueError(f"value_warmup must be between 0 and value_buffer ({self.value_buffer}), got {self.value_warmup}")
        if self.patience < 1:
            raise ValueError(f"patience must be at least 1, got {self.patience}")
        if not 1 <= self.search_episodes <= cfg.eval.episodes:
            raise ValueError(f"search_episodes must be between 1 and the raw policy's {cfg.eval.episodes} "
                             f"games (both play the same seeds), got {self.search_episodes}")


def gap_closed(gaps: list[float], tolerance: float, patience: int) -> bool:
    """Whether the last `patience` gaps (search minus raw policy) are all below `tolerance`. A negative gap
    counts: the policy has overtaken its search."""
    return len(gaps) >= patience and all(g < tolerance for g in gaps[-patience:])


def settings(params: ExpertParams, search: dict) -> dict:
    """Everything a run depends on besides its ExperimentConfig, as plain values for checkpoints and Optuna."""
    return {**asdict(params), **{k: str(v) if isinstance(v, Path) else v for k, v in search.items()}}


# --- inside the env workers ----------------------------------------------------------------------------
class ExpertEnv(BotLabels):
    """A SapEnv labelled by a guided search with its own copy of the network. The trainer reaches the two
    methods below through envs.call."""

    def __init__(self, env, model, options: dict, one_thread: bool):
        if one_thread:  # a worker process: N of them share the cores
            torch.set_num_threads(1)
        self.model, self.search_options = model, dict(options)
        super().__init__(env, GuidedSearchBot(model, **options))
        self.rank = 0  # which worker this is; the trainer sets it

    def set_network(self, weights: dict[str, np.ndarray], value_weight: float) -> int:
        """Search with this network, and this weight on its value head, from now on. Returns the current
        state's new label."""
        self.search_options["value_weight"] = self.bot.value_weight = value_weight
        self.model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        self.bot.reset()  # the rest of a plan made with the old weights
        base = self.unwrapped
        self._label(None, {"action_mask": base.action_masks()})
        return self.bot_action

    def evaluate_search(self, n_games: int, n_workers: int, seed: int, env_kwargs: dict) -> list[EpisodeRecord]:
        """This worker's share (rank, rank + n_workers, ...) of evaluate(search, n_games, seed=seed). The
        game being labelled is not touched."""
        bot = GuidedSearchBot(self.model, **self.search_options)
        return [evaluate(bot, 1, seed=seed + i, env_kwargs=env_kwargs, record_frames=False)[0]
                for i in range(self.rank, n_games, n_workers)]


def network_weights(model) -> dict[str, np.ndarray]:
    """A state dict as NumPy arrays: plain bytes in the workers' pipes, where CPU tensors would need shared
    memory (short in Docker)."""
    return {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}


def evaluate_guided(envs, n_games: int, seed: int, env_kwargs: dict) -> list[EpisodeRecord]:
    """The guided search's games on seeds seed + EVAL_SEED_OFFSET + i, spread over the env workers."""
    parts = envs.call("evaluate_search", n_games, envs.num_envs, seed, env_kwargs)
    return sorted((r for part in parts for r in part), key=lambda r: r.seed)


# --- the loop ----------------------------------------------------------------------------------------------
def compare(raw: list[EpisodeRecord], searched: list[EpisodeRecord]) -> dict[str, float]:
    """exit/*: the raw policy and its search on the same games. exit/gap is in battles won, not games: the search
    wins nearly every game against a weak benchmark, so a gap in games would close without the policy
    having caught up."""
    policy, search = summarize_records(raw, prefix=""), summarize_records(searched, prefix="")
    out = {f"exit/{who}_{k}": m[k] for who, m in (("policy", policy), ("search", search))
           for k in ("win_rate", "battle_win_rate")}
    out["exit/gap"] = out["exit/search_battle_win_rate"] - out["exit/policy_battle_win_rate"]
    out["exit/game_gap"] = out["exit/search_win_rate"] - out["exit/policy_win_rate"]
    return out


def expert_iteration(cfg: ExperimentConfig, run_name: str | None = None, params: ExpertParams | None = None, *,
                     search: dict | None = None, resume: bool = False, log_fn=print) -> TrainResult:
    """Run the loop in the module docstring for at most cfg.run.n_updates iterations.

    From cfg it uses run (init_from: the network to start from), ppo's n_steps, lr, n_epochs, minibatch_size,
    max_grad_norm, gamma and gamma_mode, selfplay.ghosts_from (opponents of the training games, else
    random teams), eval (not `every`: every iteration is evaluated) and env.
    search: SearchBot settings (beam, depth, k_ghosts, ghosts, budget_ms, seed) on top of SEARCH_DEFAULTS."""
    params = params or ExpertParams()
    search = {**SEARCH_DEFAULTS, **(search or {})}
    cfg.validate()
    params.validate(cfg)
    require_policy_arch(cfg)
    device = get_device()
    torch.manual_seed(cfg.run.seed)
    rng = np.random.default_rng(cfg.run.seed)
    objective = objective_for(cfg)
    bench_pool, _ = open_benchmark(cfg, log_fn)
    eval_seed, eval_env = cfg.run.seed, cfg.env_kwargs()  # run_evals's games against random teams ...
    if bench_pool is not None:                            # ... or against the benchmark
        eval_seed, eval_env = BENCH_SEED, {**eval_env, "opponent_fn": GhostOpponent(bench_pool, frozen_prob=1.0)}

    model = build_model(cfg, OBS_SIZE, len(ACTIONS)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.ppo.lr, eps=1e-5)

    with Run(cfg, run_name, study_name=STUDY, resume=resume) as run:
        run.set_user_attr("objective", objective)
        run.set_user_attr("expert", settings(params, search))
        ckpt_dir = run.dir / "checkpoints"
        loaded: list[dict] = []
        start = _resume_from(ckpt_dir, [model], [opt], device, cfg.run.allow_engine_mismatch, loaded) if resume else 0
        gaps: list[float] = []
        value_on = params.value_warmup == 0  # does V guide the search yet?
        if start:
            state = loaded[0]["expert"]
            gaps, run.best_value, value_on = list(state["gaps"]), state["best"], state["value_on"]
            run.set_user_attr("resumed_from_update", start)
        elif cfg.run.init_from:
            load_weights(cfg.run.init_from, [model], device, cfg.run.allow_engine_mismatch)
            run.set_user_attr("init_from", cfg.run.init_from)
        done = start - 1

        def save(name: str, **extra) -> None:
            save_checkpoint(ckpt_dir / f"{name}.pt", model, opt, cfg, done, run=run.name, **extra,
                            expert={"settings": settings(params, search), "gaps": gaps, "best": run.best_value,
                                    "value_on": value_on})

        options = {**search, "prior_weight": params.prior_weight, "value_weight": params.value_weight * value_on,
                   "explore": params.explore, "value_clip": params.value_clip, "value_scale": cfg.env.win_reward}
        worker_model = copy.deepcopy(model).cpu().eval()  # a copy in sync envs too: training must not change it
        n_envs = cfg.run.n_envs
        envs, obs, mask = make_vec_env(
            n_envs, async_envs=cfg.run.async_envs, seed=cfg.run.seed, **cfg.env_kwargs(),
            wrappers=[partial(ExpertEnv, model=worker_model, options=options, one_thread=cfg.run.async_envs)])
        try:
            envs.set_attr("rank", list(range(n_envs)))
            if cfg.selfplay.ghosts_from:
                pool = make_pool(cfg.selfplay)
                import_ghosts(pool, cfg.selfplay.ghosts_from, random.Random(cfg.run.seed), cfg.run.allow_engine_mismatch)
                envs.set_attr("opponent_fn", [GhostOpponent(pool, frozen_prob=1.0) for _ in range(n_envs)])
            values = ValueBuffer(params.value_buffer, OBS_SIZE, rng)
            games = BotGames(envs, obs, mask, values, rng, gamma=cfg.ppo.gamma, gamma_mode=cfg.ppo.gamma_mode)
            if log_fn:
                log_fn(f"run '{run.name}' -> {run.dir}  (expert iteration, {device}, {cfg.run.arch} {cfg.run.hidden}, "
                       f"from {f'iteration {start}' if start else cfg.run.init_from or 'scratch'})")

            for it in range(start, cfg.run.n_updates):
                if gap_closed(gaps, params.tolerance, params.patience):
                    if log_fn:
                        log_fn(f"stopping: the gap was below {params.tolerance} for {params.patience} iterations")
                    break
                t0 = time.time()
                s_obs, s_mask, labels, share = games.collect(model, cfg.ppo.n_steps, params.beta, device)
                sps = len(s_obs) / (time.time() - t0)
                model.observe(s_obs)
                metrics = fit(model, opt, len(s_obs), lambda mb: cloning_loss(
                    model, s_obs[mb], s_mask[mb], labels[mb], values.sample(len(mb), device), params.value_coef), cfg.ppo, device)
                value_on = value_on or len(values) >= params.value_warmup
                value_weight = params.value_weight * value_on
                games.labels = np.asarray(envs.call("set_network", network_weights(model), value_weight))
                metrics.update({"distill/beta": params.beta, "distill/teacher_share": share,
                                "distill/value_samples": float(len(values)), "exit/value_weight": value_weight,
                                "perf/sps": sps})

                replays = run.dir / "replays"
                ev, _ = run_evals([model], cfg, it, replays, bench_pool=bench_pool, env_kwargs=cfg.env_kwargs())
                file = f"update_{it:04d}.jsonl"
                raw = load_replays((replays if bench_pool is None else replays / "bench") / file)
                searched = evaluate_guided(envs, params.search_episodes, eval_seed, eval_env)
                save_replays(searched, replays / "search" / file)
                metrics.update({**ev, **compare(raw[: params.search_episodes], searched)})

                done = it
                gaps.append(metrics["exit/gap"])
                improved = run.report(it, ev[objective])
                save("latest")
                if improved:
                    save("best", **ev)
                if cfg.run.checkpoint_every and (it + 1) % cfg.run.checkpoint_every == 0:
                    save(f"update_{it:04d}")
                    prune_checkpoints(ckpt_dir, keep=cfg.run.keep_checkpoints)
                run.log(it, metrics)
                if log_fn:
                    log_fn(f"iter {it:4d} | ce {metrics['distill/ce']:.4f} | agree {metrics['distill/agree']:.0%} | "
                           f"value mse {metrics.get('distill/value_mse', float('nan')):.4f} | battles: policy "
                           f"{metrics['exit/policy_battle_win_rate']:.0%}, search {metrics['exit/search_battle_win_rate']:.0%}, "
                           f"gap {metrics['exit/gap']:+.1%} | {objective} {ev[objective]:.0%} | {sps:.1f} sps")
        finally:
            envs.close()
    return TrainResult(run.name, run.dir, run.best_value, model, [model])


# --- CLI -------------------------------------------------------------------------------------------------------
def check_resume(run_dir: Path, cfg: ExperimentConfig, params: ExpertParams, search: dict) -> str | None:
    """Before --resume: raise ConfigMismatchError if anything but MAY_CHANGE and the number of iterations
    differs from the run so far. Returns why there is nothing left to do, or None."""
    check_resume_config(run_dir, cfg)
    path = run_dir / "checkpoints" / "latest.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    saved, new = ckpt["expert"]["settings"], settings(params, {**SEARCH_DEFAULTS, **search})
    diff = {k: (saved.get(k), new.get(k)) for k in saved.keys() | new.keys()
            if k not in MAY_CHANGE and saved.get(k) != new.get(k)}
    if diff:
        lines = "\n".join(f"  {k}: {a!r} -> {b!r}" for k, (a, b) in sorted(diff.items()))
        raise ConfigMismatchError(f"--resume: these settings differ from the ones {run_dir} was started with:\n{lines}")
    if ckpt["update"] >= cfg.run.n_updates - 1:
        return f"already reached {cfg.run.n_updates} iterations"
    if gap_closed(ckpt["expert"]["gaps"], params.tolerance, params.patience):
        return f"already stopped: the gap was below {params.tolerance} for {params.patience} iterations"
    return None


def parser() -> argparse.ArgumentParser:
    d = ExpertParams()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None, help="run name (-> runs/<name>/)")
    ap.add_argument("--init-from", default="", metavar="CKPT", help="start from this checkpoint's network, e.g. a cloned search bot (default: from scratch)")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/checkpoints/latest.pt; same arguments, "
                    "only --iters, --tolerance and --patience may change")
    ap.add_argument("--arch", default=None, help="default: --init-from's, else mlp")
    ap.add_argument("--hidden", type=int, nargs="+", default=None, help="default: --init-from's, else 512 256")
    ap.add_argument("--iters", type=int, default=100, help="most iterations (default 100)")
    s = ap.add_argument_group("stopping")
    s.add_argument("--tolerance", type=float, default=d.tolerance,
                   help=f"gap in battles won, search minus raw policy, that counts as closed (default {d.tolerance})")
    s.add_argument("--patience", type=int, default=d.patience, help=f"... for this many iterations in a row (default {d.patience})")
    t = ap.add_argument_group("games and training")
    t.add_argument("--beta", type=float, default=d.beta, help=f"chance that the search plays a game itself (default {d.beta})")
    t.add_argument("--ghosts-from", action="append", default=[], metavar="RUN|FILE", help="opponents: saved ghost pools (default: random teams)")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--value-coef", type=float, default=d.value_coef)
    t.add_argument("--gamma", type=float, default=PPOParams.gamma, help="discount of the returns; as --init-from's")
    t.add_argument("--gamma-mode", choices=GAMMA_MODES, default=PPOParams.gamma_mode)
    t.add_argument("--n-envs", type=int, default=8, help="env workers, each with its own search (default 8)")
    t.add_argument("--n-steps", type=int, default=128, help="labelled states per env per iteration (default 128)")
    t.add_argument("--n-epochs", type=int, default=2)
    t.add_argument("--minibatch-size", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--runs-dir", default=RunConfig.runs_dir)
    t.add_argument("--checkpoint-every", type=int, default=10, help="iterations between update_XXXX.pt, all kept (0 = none; default 10)")
    e = ap.add_argument_group("evaluation, after every iteration")
    e.add_argument("--benchmark", default="", metavar="FILE", help="play against this benchmark and pick best.pt by games won "
                   "(default: random teams, battles won)")
    e.add_argument("--eval-episodes", type=int, default=100, help="games of the raw policy (default 100)")
    e.add_argument("--search-episodes", type=int, default=d.search_episodes,
                   help=f"games of the guided search, the first of the same seeds (default {d.search_episodes})")
    e.add_argument("--greedy", action="store_true", help="the raw policy plays its most likely action instead of sampling")
    g = ap.add_argument_group("guidance (agents/ppo/analysis/guided_search.py)")
    g.add_argument("--prior-weight", type=float, default=d.prior_weight, help=f"points per nat in the beam (default {d.prior_weight})")
    g.add_argument("--value-weight", type=float, default=d.value_weight, help=f"points of battle score per battle of V (default {d.value_weight})")
    g.add_argument("--explore", type=float, default=d.explore, help=f"uniform share mixed into the prior (default {d.explore})")
    g.add_argument("--value-clip", type=float, default=d.value_clip, help=f"largest difference in V that counts, in battles (default {d.value_clip})")
    g.add_argument("--value-warmup", type=int, default=None, help="value samples (states of games the search played) before V guides "
                   f"the search (default 0 with --init-from, else {d.value_warmup})")
    add_search_options(ap, **SEARCH_DEFAULTS)
    return ap


def main(argv=None) -> None:
    ap = parser()
    args = ap.parse_args(argv)
    if args.resume and not args.name:
        ap.error("--resume needs --name")
    net = {"arch": "mlp", "hidden": (512, 256)}
    if args.init_from:
        net = checkpoint_network(args.init_from)
    if args.value_warmup is None:
        args.value_warmup = 0 if args.init_from else ExpertParams.value_warmup
    net.update({k: v for k, v in (("arch", args.arch), ("hidden", args.hidden)) if v is not None})
    cfg = ExperimentConfig.from_flat(
        **net, init_from=args.init_from, n_updates=args.iters, lr=args.lr, gamma=args.gamma, gamma_mode=args.gamma_mode,
        n_envs=args.n_envs, n_steps=args.n_steps, n_epochs=args.n_epochs, minibatch_size=args.minibatch_size,
        ghosts_from=tuple(args.ghosts_from), seed=args.seed, runs_dir=args.runs_dir, eval_every=1,
        eval_episodes=args.eval_episodes, eval_greedy=args.greedy, benchmark=args.benchmark,
        checkpoint_every=args.checkpoint_every, keep_checkpoints=0,
    )
    params = ExpertParams(**{f: getattr(args, f) for f in ExpertParams.__dataclass_fields__ if hasattr(args, f)})
    search = search_options(ap, args, "search", "")
    try:
        params.validate(cfg)
        if args.resume and (why := check_resume(Path(args.runs_dir) / args.name, cfg, params, search)):
            print(f"run '{args.name}' {why}; nothing to do")
            return
    except (ValueError, ConfigMismatchError) as e:
        raise SystemExit(str(e)) from None
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    result = expert_iteration(cfg, args.name, params, search=search, resume=args.resume)
    print(f"done: {result.run_name} -> {result.run_dir}  (best {objective_for(cfg)}: {result.best_objective})")


if __name__ == "__main__":  # async envs spawn subprocesses
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; the last finished iteration is saved, relaunch with --resume", file=sys.stderr)
        sys.exit(130)

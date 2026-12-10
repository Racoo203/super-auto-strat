"""Hyperparameters and device selection, in one place so the notebook and a script share them."""

import os
from dataclasses import asdict, dataclass

import torch


@dataclass
class PPOConfig:
    # --- parallel actors (the "for actor = 1..N" loop in the paper) ---
    n_envs: int = 8          # N: number of environments stepped in lockstep
    n_steps: int = 128       # T: steps collected per env per update -> batch = N * T
    async_envs: bool = True  # True: one process per env (real parallelism). False: in-process.

    # --- returns / advantages ---
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # --- optimisation ---
    lr: float = 2.5e-4
    n_epochs: int = 4        # K: passes over the collected batch
    minibatch_size: int = 256  # M <= N * T
    clip_eps: float = 0.2
    max_grad_norm: float = 0.5

    # --- loss weights (paper: L = L_clip - c1 * L_vf + c2 * S) ---
    value_coef: float = 0.5    # c1
    entropy_coef: float = 0.01  # c2
    normalize_advantage: bool = True  # per-minibatch (adv - mean) / std, before the clipped loss

    n_updates: int = 1000

    # --- network (agents/ppo/network.py: build_model) ---
    arch: str = "mlp"           # network.ARCHS key; "mlp" = ActorCritic
    hidden: tuple[int, ...] = (2048, 1024, 512)  # trunk layer sizes of ActorCritic
    init_from: str = ""         # checkpoint whose weights start every policy (fresh optimizer, update 0)
    # load checkpoints / ghost pools saved by a different engine (sap/version.py) with a warning
    # instead of refusing them (--resume, --init-from, --ghosts-from)
    allow_engine_mismatch: bool = False

    # --- opponents / self-play (agents/ppo/selfplay.py, sap/ghosts.py) ---
    opponent: str = "ghosts"     # "ghosts": fight teams the policies built (self-play); "random": random teams
    n_policies: int = 1          # 1: shared-policy self-play; P > 1: P agents, env i played by policy i % P
    opponents: str = "others"    # P > 1: "others" = only other policies' ghosts, "all" = anyone's
    ghost_recent: int = 32       # newest ghosts kept per round
    ghost_history: int = 64      # older ghosts kept per round (reservoir: a league of past policies)
    ghost_history_prob: float = 0.2    # chance an opponent comes from the older reservoir
    random_opponent_prob: float = 0.05  # chance of a random team anyway (a fixed reference point)
    # saved ghost pools (run dirs or ghosts/*.jsonl) loaded as frozen, never-evicted opponents
    ghosts_from: tuple[str, ...] = ()
    ghost_frozen_prob: float = 0.2     # chance an opponent comes from those frozen imports (if any)

    # --- tracking / evaluation (agents/ppo/train.py) ---
    seed: int = 0
    eval_every: int = 25        # updates between evaluations (0 = never); also saves replays
    # games per evaluation, for each kind (vs random teams, vs the benchmark, with ghosts vs the
    # pool). 200: a game win rate over fewer games is too noisy to rank trials by.
    eval_episodes: int = 200
    # benchmark file (agents/ppo/benchmark.py, e.g. benchmarks/bench-v1.jsonl). Set: the objective
    # is eval/bench/win_rate (games won against it). Empty: the old eval/battle_win_rate vs random teams.
    benchmark: str = ""
    eval_greedy: bool = False   # evaluate with argmax actions instead of sampling
    checkpoint_every: int = 50  # updates between numbered checkpoints (latest.pt: each eval + at the end)
    keep_checkpoints: int = 3  # numbered update_XXXX.pt kept per policy (0 = keep all)
    runs_dir: str = "runs"      # runs/<run name>/{checkpoints,replays,ghosts,rollouts,tb,metrics.jsonl}
    # --- data kept for later training (agents/ppo/datasets.py) ---
    log_rollouts_every: int = 0  # every k-th update's rollout -> rollouts/update_XXXX.npz (0 = never)

    @property
    def batch_size(self) -> int:
        return self.n_envs * self.n_steps

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for key in ("hidden", "ghosts_from"):
            if key in known:
                known[key] = tuple(known[key])
        return cls(**known)


def get_device() -> torch.device:
    """CUDA/MPS/etc. if available (your PC), otherwise CPU (your laptop)."""
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()
    if os.environ.get("REQUIRE_GPU", "").lower() in ("1", "true", "yes"):
        raise RuntimeError(
            f"REQUIRE_GPU is set but torch sees no GPU (torch {torch.__version__}, "
            f"built for CUDA {torch.version.cuda}). Check `make check` / `make gpu`."
        )
    return torch.device("cpu")

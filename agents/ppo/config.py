"""Experiment configuration and device selection, in one place so the notebook and the scripts share them.

An ExperimentConfig groups the settings of one training run:

    run       RunConfig        what runs where: seed, length, actors, network, checkpoints, output dir
    ppo       PPOParams        the PPO algorithm's hyperparameters (what tuning searches over)
    selfplay  SelfPlayConfig   opponents: ghost pool, number of policies, frozen imports
    eval      EvalConfig       evaluation cadence, games, benchmark (the objective)
    env       EnvConfig        SapEnv keyword arguments: rewards, penalty, episode limits

Before the split all of these were fields of one flat PPOConfig. Checkpoints and run dirs saved then
hold that flat dict; FLAT_KEYS maps each old name to its new place, and from_dict / from_flat read
both shapes. Optuna params keep the flat names, so old and new trials sit in one dashboard.
"""

import os
from dataclasses import asdict, dataclass, field, fields

import torch


@dataclass
class RunConfig:
    seed: int = 0
    n_updates: int = 1000
    # --- parallel actors (the "for actor = 1..N" loop in the paper) ---
    n_envs: int = 8          # N: number of environments stepped in lockstep
    async_envs: bool = True  # True: one process per env (real parallelism). False: in-process.
    # --- network (agents/ppo/network.py: build_model) ---
    arch: str = "mlp"           # network.ARCHS key; "mlp" = ActorCritic
    hidden: tuple[int, ...] = (2048, 1024, 512)  # trunk layer sizes of ActorCritic
    init_from: str = ""         # checkpoint whose weights start every policy (fresh optimizer, update 0)
    # load checkpoints / ghost pools saved by a different engine (sap/version.py) with a warning
    # instead of refusing them (--resume, --init-from, ghosts_from)
    allow_engine_mismatch: bool = False
    # --- output (agents/ppo/train.py) ---
    checkpoint_every: int = 50  # updates between numbered checkpoints (latest.pt: each eval + at the end)
    keep_checkpoints: int = 3  # numbered update_XXXX.pt kept per policy (0 = keep all)
    runs_dir: str = "runs"      # runs/<run name>/{checkpoints,replays,ghosts,rollouts,tb,metrics.jsonl}
    # data kept for later training (agents/ppo/datasets.py)
    log_rollouts_every: int = 0  # every k-th update's rollout -> rollouts/update_XXXX.npz (0 = never)


@dataclass
class PPOParams:
    n_steps: int = 128       # T: steps collected per env per update -> batch = N * T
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


@dataclass
class SelfPlayConfig:
    """Opponents (agents/ppo/selfplay.py, sap/ghosts.py)."""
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


@dataclass
class EvalConfig:
    """Evaluation and the run's objective (agents/ppo/train.py, benchmark.py)."""
    every: int = 25        # updates between evaluations (0 = never); also saves replays
    # games per evaluation, for each kind (vs random teams, vs the benchmark, with ghosts vs the
    # pool). 200: a game win rate over fewer games is too noisy to rank trials by.
    episodes: int = 200
    # benchmark file (agents/ppo/benchmark.py, e.g. benchmarks/bench-v1.jsonl). Set: the objective
    # is eval/bench/win_rate (games won against it). Empty: the old eval/battle_win_rate vs random teams.
    benchmark: str = ""
    greedy: bool = False   # evaluate with argmax actions instead of sampling


@dataclass
class EnvConfig:
    """SapEnv keyword arguments (sap/env/sap_env.py), used for training and every evaluation."""
    win_reward: float = 1.0
    loss_reward: float = -1.0
    draw_reward: float = 0.0
    invalid_action_penalty: float = -0.05
    max_shop_actions: int = 50  # the round ends automatically after this many shop actions
    max_rounds: int = 40


GROUPS = {"run": RunConfig, "ppo": PPOParams, "selfplay": SelfPlayConfig, "eval": EvalConfig, "env": EnvConfig}

# Old flat PPOConfig field name -> "group.field". Every leaf has exactly one flat name, so
# from_flat / to_flat are inverses; the flat names are also the Optuna param names.
FLAT_KEYS: dict[str, str] = {
    **{f.name: f"{g}.{f.name}" for g in ("run", "ppo", "selfplay", "env") for f in fields(GROUPS[g])},
    "eval_every": "eval.every",
    "eval_episodes": "eval.episodes",
    "benchmark": "eval.benchmark",
    "eval_greedy": "eval.greedy",
}
PATH_TO_FLAT = {path: flat for flat, path in FLAT_KEYS.items()}
_TUPLE_FIELDS = {"run.hidden", "selfplay.ghosts_from"}


@dataclass
class ExperimentConfig:
    run: RunConfig = field(default_factory=RunConfig)
    ppo: PPOParams = field(default_factory=PPOParams)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    env: EnvConfig = field(default_factory=EnvConfig)

    @property
    def batch_size(self) -> int:
        return self.run.n_envs * self.ppo.n_steps

    def env_kwargs(self) -> dict:
        """SapEnv keyword arguments."""
        return asdict(self.env)

    # --- nested dict: config.yaml, checkpoints --------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        """A nested dict (to_dict) or an old flat PPOConfig dict (detected: no group keys)."""
        if not any(isinstance(d.get(g), dict) for g in GROUPS):
            return cls.from_flat(d)
        groups = {}
        for g, klass in GROUPS.items():
            sub = d.get(g) or {}
            known = {k: v for k, v in sub.items() if k in klass.__dataclass_fields__}
            for k in known:
                if f"{g}.{k}" in _TUPLE_FIELDS:
                    known[k] = tuple(known[k])
            groups[g] = klass(**known)
        return cls(**groups)

    # --- flat dict: old checkpoints, Optuna params ----------------------------------
    def to_flat(self) -> dict:
        nested = self.to_dict()
        return {flat: nested[path.split(".")[0]][path.split(".")[1]] for flat, path in FLAT_KEYS.items()}

    @classmethod
    def from_flat(cls, d: dict | None = None, **kw) -> "ExperimentConfig":
        """From old flat PPOConfig names, e.g. from_flat(n_updates=300, lr=1e-4). Unknown keys (fields
        that no longer exist) are ignored, so any old checkpoint's cfg dict loads."""
        nested: dict[str, dict] = {g: {} for g in GROUPS}
        for k, v in {**(d or {}), **kw}.items():
            if k in FLAT_KEYS:
                g, leaf = FLAT_KEYS[k].split(".")
                nested[g][leaf] = v
        return cls.from_dict(nested) if any(nested.values()) else cls()

    def with_flat(self, **kw) -> "ExperimentConfig":
        """A copy with some fields changed, by flat name: cfg.with_flat(n_updates=3, lr=1e-4)."""
        unknown = set(kw) - set(FLAT_KEYS)
        if unknown:
            raise TypeError(f"not config fields: {sorted(unknown)}")
        return self.from_flat(self.to_flat(), **kw)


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

"""Experiment configuration and device selection, in one place so the notebook and the scripts share them.

An ExperimentConfig groups the settings of one training run:

    run       RunConfig        what runs where: seed, length, actors, network, checkpoints, output dir
    ppo       PPOParams        the PPO algorithm's hyperparameters (what tuning searches over)
    selfplay  SelfPlayConfig   opponents: ghost pool, number of policies, frozen imports
    eval      EvalConfig       evaluation cadence, games, benchmark (the objective)
    env       EnvConfig        SapEnv keyword arguments: rewards, penalty, episode limits
    pbt       PBTConfig        population-based training (off by default)
    dqn       DQNConfig        the DQN baseline's hyperparameters (agents/dqn; PPO runs ignore them)

Before the split all of these were fields of one flat PPOConfig. Checkpoints and run dirs saved then
hold that flat dict; FLAT_KEYS maps each old name to its new place, and from_dict / from_flat read
both shapes. Optuna params keep the flat names, so old and new trials sit in one dashboard.

Experiments are YAML files under configs/ (OmegaConf, no Hydra), loaded by load_config. Lowest to
highest precedence: these dataclass defaults < the files in the YAML's `defaults:` list < the
experiment file < --from-trial params < `group.key=value` overrides:

    # configs/experiments/baseline-selfplay.yaml
    defaults: [../base.yaml]
    run: {n_updates: 5000}
    selfplay: {opponent: ghosts}

    cfg = load_config("configs/experiments/baseline-selfplay.yaml", ["ppo.lr=1e-4"])
"""

import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException


@dataclass
class RunConfig:
    seed: int = 0
    n_updates: int = 1000
    # --- parallel actors (the "for actor = 1..N" loop in the paper) ---
    n_envs: int = 8          # N: number of environments stepped in lockstep
    async_envs: bool = True  # True: one process per env (real parallelism). False: in-process.
    # --- network (agents/ppo/core/network.py: build_model) ---
    arch: str = "mlp"           # network.ARCHS key: "mlp" = ActorCritic, "simba" = SimbaActorCritic, "entity" = EntityActorCritic, "dueling" = the Q-network of agents/dqn
    hidden: tuple[int, ...] = (2048, 1024, 512)  # trunk layer sizes; simba, entity: the width, once per block / transformer layer
    shared_trunk: bool = True   # False: the value head gets its own trunk (same sizes, about twice the parameters)
    init_from: str = ""         # checkpoint whose weights start every policy (fresh optimizer, update 0)
    # load checkpoints / ghost pools saved by a different engine (sap/version.py) with a warning
    # instead of refusing them (--resume, init_from, selfplay.ghosts_from)
    allow_engine_mismatch: bool = False
    # --- output (agents/ppo/train.py) ---
    checkpoint_every: int = 50  # updates between numbered checkpoints (latest.pt: each eval + at the end)
    keep_checkpoints: int = 3  # numbered update_XXXX.pt kept per policy (0 = keep all)
    runs_dir: str = "runs"      # runs/<run name>/{checkpoints,replays,ghosts,rollouts,tb,metrics.jsonl}
    # data kept for later training (agents/ppo/analysis/datasets.py)
    log_rollouts_every: int = 0  # every k-th update's rollout -> rollouts/update_XXXX.npz (0 = never)


@dataclass
class PPOParams:
    # "ppo"; or a vanilla policy gradient (loss -log pi * A, one step on the whole batch per update):
    # "a2c" with GAE advantages, "reinforce" with Monte-Carlo ones (lambda 1). See effective().
    algo: str = "ppo"
    n_steps: int = 128       # T: steps collected per env per update -> batch = N * T
    # --- returns / advantages ---
    # "round": discount once per round (gamma on the step that ended it, 1.0 on shop actions), so
    # extra shop actions cost nothing (docs/decisions/0005-round-discount.md). "step": once per env
    # step, the behaviour before gamma_mode existed; saved configs without the key load as "step".
    gamma_mode: str = "round"
    gamma: float = 0.97      # per round in "round" mode, per step in "step" mode
    gae_lambda: float = 0.95  # per step in both modes
    # --- optimisation ---
    lr: float = 2.5e-4
    n_epochs: int = 4        # K: passes over the collected batch
    minibatch_size: int = 256  # M <= N * T; 0 = the whole batch
    clip_eps: float = 0.2
    max_grad_norm: float = 0.5
    # --- loss weights (paper: L = L_clip - c1 * L_vf + c2 * S) ---
    value_coef: float = 0.5    # c1
    entropy_coef: float = 0.01  # c2
    normalize_advantage: bool = True  # per-minibatch (adv - mean) / std, before the policy loss
    # --- staying near a warm start (needs run.init_from; docs/training.md "Behaviour-cloning warm start") ---
    bc_kl_coef: float = 0.0   # weight of KL(run.init_from's policy || policy) at update 0; 0 = off
    bc_kl_updates: int = 200  # N: the weight falls linearly and is 0 from update N on

    def bc_kl_coef_at(self, update: int) -> float:
        """The weight of the KL-to-teacher penalty at `update`: bc_kl_coef * (1 - update / N), then 0."""
        if self.bc_kl_coef <= 0:
            return 0.0
        return self.bc_kl_coef * max(0.0, 1.0 - update / self.bc_kl_updates)

    def effective(self) -> "PPOParams":
        """The params the update really uses: `algo` overrides the settings that define it. "a2c" and
        "reinforce" take one step on the whole batch (the plain gradient is only valid at the policy
        that collected the data), and "reinforce" uses gae_lambda 1. Both ignore clip_eps."""
        if self.algo == "ppo":
            return self
        lam = 1.0 if self.algo == "reinforce" else self.gae_lambda
        return replace(self, n_epochs=1, minibatch_size=0, gae_lambda=lam)


@dataclass
class SelfPlayConfig:
    """Opponents (agents/ppo/selfplay/pool.py, sap/ghosts.py)."""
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
    # how a ghost is picked within the chosen group (agents/ppo/selfplay/pfsp.py):
    # "uniform" = any matching ghost; "pfsp" = by source, weighted (1 - win rate vs it)^pfsp_power
    sampling: str = "uniform"
    pfsp_power: float = 2.0  # p: higher = focus harder on the sources the policy loses to (0 = uniform per source)
    pfsp_ema: float = 0.05   # step of the running win rate per battle (per policy, source, round bucket)


@dataclass
class EvalConfig:
    """Evaluation and the run's objective (agents/ppo/train.py, evaluation/benchmark.py)."""
    every: int = 25        # updates between evaluations (0 = never); also saves replays
    # games per evaluation, for each kind (vs random teams, vs the benchmark, with ghosts vs the
    # pool). 200: a game win rate over fewer games is too noisy to rank trials by.
    episodes: int = 200
    # benchmark file (agents/ppo/evaluation/benchmark.py, e.g. benchmarks/bench-v1.jsonl). Set: the objective
    # is eval/bench/<objective>. Empty: the old eval/battle_win_rate vs random teams.
    benchmark: str = ""
    # which benchmark score ranks the run (Optuna, best.pt): "win_rate" = games won; "battle_win_rate" =
    # battles won, which still separates weak policies that win almost no games (docs/decisions/0007-tuning-objective.md)
    objective: str = "win_rate"
    benchmark_only: bool = False  # play only the benchmark games: no random-team, ghost-pool or head-to-head ones
    greedy: bool = False   # evaluate with argmax actions instead of sampling


@dataclass
class EnvConfig:
    """SapEnv keyword arguments (sap/env/sap_env.py), used for training and every evaluation."""
    win_reward: float = 1.0
    loss_reward: float = -1.0
    draw_reward: float = 0.0
    invalid_action_penalty: float = -0.05
    max_shop_actions: int = 30  # the round ends automatically after this many shop actions (was 50)
    max_rounds: int = 40


# Genes PBT may evolve: the PPOParams fields, plus ghost_history_prob (SelfPlayConfig).
PBT_PPO_GENES = ("lr", "entropy_coef", "clip_eps", "gae_lambda")
PBT_GENES = (*PBT_PPO_GENES, "ghost_history_prob")


def _default_pbt_bounds() -> dict[str, list[float]]:
    return {
        "lr": [1e-5, 1e-3],
        "entropy_coef": [1e-4, 0.1],
        "clip_eps": [0.05, 0.4],
        "gae_lambda": [0.8, 0.999],
        "ghost_history_prob": [0.02, 0.8],
    }


@dataclass
class PBTConfig:
    """Population-based training (agents/ppo/selfplay/pbt.py, docs/decisions/0004-pbt.md).

    With enabled, the run trains population (+1 with exploiter) policies, each with its own genes.
    Every `interval` updates the bottom `truncation` share copies a random top member's weights,
    optimizer state and genes, then multiplies each gene by a random choice of perturb_factors
    (clipped to bounds). Fitness = benchmark game win rate + trueskill_weight * (mu - 3 sigma) / 50
    from in-population head-to-heads."""
    enabled: bool = False
    population: int = 4            # members ranked by fitness (the exploiter, if any, comes on top)
    interval: int = 50             # updates between exploit/explore steps
    truncation: float = 0.25       # share of members replaced (bottom) / used as donors (top); >= 1 each
    perturb_factors: tuple[float, ...] = (0.8, 1.2)
    genes: tuple[str, ...] = PBT_GENES
    bounds: dict[str, list[float]] = field(default_factory=_default_pbt_bounds)  # gene -> [low, high]
    bench_episodes: int = 100      # benchmark games per member per step (eval.benchmark)
    h2h_episodes: int = 50         # games per ordered pair of members (and for the exploiter vs the leader)
    trueskill_weight: float = 1.0  # weight of the scaled TrueSkill term in the fitness
    exploiter: bool = False        # one extra policy trained only against the leader's ghosts


@dataclass
class DQNConfig:
    """n-step double DQN (agents/dqn/, docs/training.md "The masked DQN baseline"). Only
    `python -m agents.dqn.run` reads this group. It takes the steps per update, gamma and gamma_mode
    from the ppo group, so both algorithms see the same env steps per update and the same returns."""
    n_step: int = 5                # rewards summed before bootstrapping (fewer if the game ends first)
    # --- replay (agents/dqn/replay.py) ---
    buffer_size: int = 200_000     # transitions kept, all envs together; about 2.5 kB each, so 0.5 GB of RAM
    learning_starts: int = 20_000  # transitions in the buffer before the first gradient step (again after --resume)
    # --- optimisation ---
    lr: float = 1e-4
    batch_size: int = 256          # transitions per gradient step
    train_every: int = 16          # env steps (all envs together) per gradient step
    target_update_every: int = 1000  # gradient steps between copies of the online network into the target network
    max_grad_norm: float = 10.0
    # --- exploration: with probability epsilon a uniformly random LEGAL action, else the best one ---
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 500_000  # env steps over which epsilon falls linearly from start to end

    def epsilon_at(self, env_steps: int) -> float:
        """Epsilon after `env_steps` env steps (all envs together)."""
        done = min(1.0, env_steps / self.epsilon_decay_steps) if self.epsilon_decay_steps else 1.0
        return self.epsilon_start + done * (self.epsilon_end - self.epsilon_start)

    def validate(self) -> None:
        for name in ("n_step", "buffer_size", "learning_starts", "batch_size", "train_every", "target_update_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"dqn.{name} must be >= 1, got {getattr(self, name)}")
        for name in ("lr", "max_grad_norm"):
            if getattr(self, name) <= 0:
                raise ValueError(f"dqn.{name} must be > 0, got {getattr(self, name)}")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("dqn needs 0 <= epsilon_end <= epsilon_start <= 1, got "
                             f"{self.epsilon_end} and {self.epsilon_start}")
        if self.epsilon_decay_steps < 0:
            raise ValueError(f"dqn.epsilon_decay_steps must be >= 0, got {self.epsilon_decay_steps}")


ALGOS = ("ppo", "reinforce", "a2c")  # PPOParams.algo (agents/ppo/core/losses.py policy_loss)
OBJECTIVES = ("win_rate", "battle_win_rate")  # EvalConfig.objective (agents/ppo/train.py objective_for)
GAMMA_MODES = ("round", "step")  # PPOParams.gamma_mode (agents/ppo/core/rollout.py step_gammas)

GROUPS = {"run": RunConfig, "ppo": PPOParams, "selfplay": SelfPlayConfig, "eval": EvalConfig, "env": EnvConfig,
          "pbt": PBTConfig, "dqn": DQNConfig}

# Old flat PPOConfig field name -> "group.field". Every leaf has exactly one flat name, so
# from_flat / to_flat are inverses; the flat names are also the Optuna param names.
FLAT_KEYS: dict[str, str] = {
    **{f.name: f"{g}.{f.name}" for g in ("run", "ppo", "selfplay", "env") for f in fields(GROUPS[g])},
    "eval_every": "eval.every",
    "eval_episodes": "eval.episodes",
    "benchmark": "eval.benchmark",
    "eval_objective": "eval.objective",
    "eval_benchmark_only": "eval.benchmark_only",
    "eval_greedy": "eval.greedy",
    **{f"{g}_{f.name}": f"{g}.{f.name}" for g in ("pbt", "dqn") for f in fields(GROUPS[g])},
}
PATH_TO_FLAT = {path: flat for flat, path in FLAT_KEYS.items()}
_TUPLE_FIELDS = {"run.hidden", "selfplay.ghosts_from", "pbt.perturb_factors", "pbt.genes"}


@dataclass
class ExperimentConfig:
    run: RunConfig = field(default_factory=RunConfig)
    ppo: PPOParams = field(default_factory=PPOParams)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    pbt: PBTConfig = field(default_factory=PBTConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)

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
        """A nested dict (to_dict) or an old flat PPOConfig dict (detected: no group keys).

        A saved ppo group with a gamma but no gamma_mode predates per-round discounting: it loads
        as gamma_mode="step", the discount it was trained with."""
        if not any(isinstance(d.get(g), dict) for g in GROUPS):
            return cls.from_flat(d)
        ppo = d.get("ppo") or {}
        if "gamma" in ppo and "gamma_mode" not in ppo:
            d = {**d, "ppo": {**ppo, "gamma_mode": "step"}}
        groups = {}
        for g, klass in GROUPS.items():
            sub = d.get(g) or {}
            known = {k: v for k, v in sub.items() if k in klass.__dataclass_fields__}
            for k in known:
                if f"{g}.{k}" in _TUPLE_FIELDS:
                    known[k] = tuple(known[k])
            groups[g] = klass(**known)
        cfg = cls(**groups)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.ppo.algo not in ALGOS:
            raise ValueError(f"ppo.algo must be one of {ALGOS}, got {self.ppo.algo!r}")
        if self.ppo.gamma_mode not in GAMMA_MODES:
            raise ValueError(f"ppo.gamma_mode must be one of {GAMMA_MODES}, got {self.ppo.gamma_mode!r}")
        if self.ppo.bc_kl_coef < 0:
            raise ValueError(f"ppo.bc_kl_coef must be >= 0, got {self.ppo.bc_kl_coef}")
        if self.ppo.bc_kl_coef:
            if not self.run.init_from:
                raise ValueError("ppo.bc_kl_coef needs run.init_from: the penalty keeps the policy near that checkpoint's")
            if self.ppo.bc_kl_updates < 1:
                raise ValueError(f"ppo.bc_kl_updates must be >= 1 with ppo.bc_kl_coef, got {self.ppo.bc_kl_updates}")
        if self.eval.objective not in OBJECTIVES:
            raise ValueError(f"eval.objective must be one of {OBJECTIVES}, got {self.eval.objective!r}")
        if self.eval.benchmark_only and not self.eval.benchmark:
            raise ValueError("eval.benchmark_only needs eval.benchmark: there would be nothing to evaluate")
        self.dqn.validate()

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


# --- YAML files (OmegaConf) ----------------------------------------------------------------
class ConfigError(ValueError):
    """A config file, override or trial param that doesn't fit ExperimentConfig."""


Layer = tuple[str, dict]  # (where it came from, nested dict of the keys it sets)
# Top-level sections a config file may hold besides the groups: tune.py's search space, sweep.py's variants.
SEARCH_KEY = "search"
SWEEP_KEY = "sweep"
EXTRA_SECTIONS = (SEARCH_KEY, SWEEP_KEY)


def config_layers(path: str | Path | None = None, overrides=(), trial_params: dict | None = None,
                  ignore: tuple[str, ...] = EXTRA_SECTIONS) -> list[Layer]:
    """Every source of settings, lowest precedence first:

        files in the YAML's `defaults:` list (paths relative to that file, in order, recursively)
        < the YAML file itself < trial_params (flat names, from --from-trial) < overrides ("group.key=value")

    The dataclass defaults sit below all of them (merge_layers). Top-level sections in `ignore`
    (default: tune.py's `search:`, sweep.py's `sweep:`) are dropped from files, so a tuning file also works as an
    experiment file. Unknown keys raise ConfigError.
    """
    layers: list[Layer] = []
    if path is not None:
        layers += _file_layers(Path(path), ignore, ())
    if trial_params:
        unknown = set(trial_params) - set(FLAT_KEYS)
        if unknown:
            raise ConfigError(f"--from-trial: not config fields: {sorted(unknown)}")
        layers.append(("--from-trial", _nest({FLAT_KEYS[k]: v for k, v in trial_params.items()})))
    if overrides:
        bad = [o for o in overrides if "=" not in o]
        if bad:
            raise ConfigError(f"overrides must be group.key=value (e.g. ppo.lr=1e-4), got {bad}")
        layers.append(("overrides", _check(OmegaConf.to_container(OmegaConf.from_dotlist(list(overrides))), "overrides")))
    return layers


def merge_layers(layers: list[Layer]) -> ExperimentConfig:
    """The dataclass defaults with every layer merged on top, in order, type-checked."""
    merged = OmegaConf.structured(ExperimentConfig)
    for source, layer in layers:
        try:
            merged = OmegaConf.merge(merged, layer)
        except OmegaConfBaseException as e:
            raise ConfigError(f"{source}: {e}") from None
    cfg = OmegaConf.to_object(merged)
    try:
        cfg.validate()
    except ValueError as e:
        raise ConfigError(str(e)) from None
    return cfg


def load_config(path: str | Path | None = None, overrides=(), trial_params: dict | None = None,
                ignore: tuple[str, ...] = EXTRA_SECTIONS) -> ExperimentConfig:
    """config_layers merged onto the defaults: load_config("configs/experiments/x.yaml", ["ppo.lr=1e-4"])."""
    return merge_layers(config_layers(path, overrides, trial_params, ignore))


def layers_set(layers: list[Layer], dotted: str) -> bool:
    """Whether any layer sets `dotted` ("run.hidden")."""
    group, key = dotted.split(".")
    return any(key in (layer.get(group) or {}) for _, layer in layers)


def to_yaml(cfg: ExperimentConfig) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(cfg))


def file_sections(path: str | Path, key: str) -> list[Layer]:
    """The top-level `key` section of the YAML file and of every file in its `defaults:` list, in
    the same order as config_layers (lowest precedence first). For extra sections such as tune.py's
    `search:` or sweep.py's `sweep:`, which ExperimentConfig doesn't hold."""
    return [(str(p), data[key]) for p, data in _read_files(Path(path), ()) if data.get(key) is not None]


def _file_layers(path: Path, ignore: tuple[str, ...], stack: tuple[Path, ...]) -> list[Layer]:
    layers: list[Layer] = []
    for p, data in _read_files(path, stack):
        data = {k: v for k, v in data.items() if k not in ignore}
        layers.append((str(p), _check(data, str(p))))
    return layers


def _read_files(path: Path, stack: tuple[Path, ...]) -> list[tuple[Path, dict]]:
    """(path, contents without `defaults`) for each file in path's defaults (recursively), then path."""
    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(p) for p in (*stack, resolved))
        raise ConfigError(f"defaults: cycle {chain}")
    if not path.exists():
        where = f" (in the defaults of {stack[-1]})" if stack else ""
        raise ConfigError(f"no config file {path}{where}")
    data = OmegaConf.to_container(OmegaConf.load(path)) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    defaults = data.pop("defaults", []) or []
    if isinstance(defaults, str):
        defaults = [defaults]
    files: list[tuple[Path, dict]] = []
    for d in defaults:
        files += _read_files(path.parent / d, (*stack, resolved))
    files.append((path, data))
    return files


def _nest(dotted: dict) -> dict:
    out: dict[str, dict] = {}
    for path, v in dotted.items():
        group, key = path.split(".")
        out.setdefault(group, {})[key] = v
    return out


def _check(data: dict, source: str) -> dict:
    """Refuse keys ExperimentConfig doesn't have, pointing old flat names at their new place."""
    problems = []
    for group, sub in data.items():
        if group not in GROUPS:
            hint = f" (now {FLAT_KEYS[group]})" if group in FLAT_KEYS else ""
            problems.append(f"{group}{hint}")
            continue
        if not isinstance(sub, dict):
            problems.append(f"{group} (a group: expected a mapping, got {sub!r})")
            continue
        for key in sub:
            if key not in GROUPS[group].__dataclass_fields__:
                hint = f" (did you mean {FLAT_KEYS[key]}?)" if key in FLAT_KEYS else ""
                problems.append(f"{group}.{key}{hint}")
    if problems:
        raise ConfigError(f"{source}: unknown config keys: {', '.join(problems)}. "
                          f"Groups: {', '.join(GROUPS)}; fields: agents/ppo/config.py")
    return data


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

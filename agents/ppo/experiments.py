"""Run tracking: one Optuna trial per training run, plus TensorBoard curves and a metrics file.

    with Run(cfg, "baseline") as run:
        run.log(update, {"train/win_rate": 0.4, "loss/policy": 0.01})
        run.report(update, eval_battle_win_rate)   # the objective (best value wins)

Where things go (runs_dir defaults to cfg.run.runs_dir = "runs"):
    runs/optuna.db                  every run as a trial of study "ppo" (params, value, attrs,
                                    incl. engine_version / engine_fingerprint: sap/version.py)
    runs/<run>/tb/                  TensorBoard event files
    runs/<run>/metrics.jsonl        one JSON line per update (pandas.read_json(lines=True))
    runs/<run>/config.yaml          the resolved ExperimentConfig (load_run_config; older runs: config.json)
    runs/<run>/checkpoints/, replays/   written by train.py

View:
    optuna-dashboard sqlite:///runs/optuna.db
    tensorboard --logdir runs

Tracking never stops training: once a run has started, an Optuna storage error (the study or
trial deleted in the dashboard, a locked or broken optuna.db) logs a warning and training carries
on. Checkpoints, metrics.jsonl and TensorBoard don't depend on Optuna. Only `optuna.TrialPruned`
(a pruning decision, not an error) propagates.
"""

import json
import logging
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import optuna

from sap.version import engine_stamp

from .config import ExperimentConfig, to_yaml

STUDY_NAME = "ppo"
LOG_SCALE_PARAMS = {"lr"}  # must match how tune.py suggests them (Optuna checks the log flag)

log = logging.getLogger(__name__)


def default_storage(runs_dir: str | Path = "runs") -> str:
    Path(runs_dir).mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{Path(runs_dir).as_posix()}/optuna.db"


def _git_commit() -> str:
    """Short commit (+"-dirty"). Inside the Docker image there is no .git: the build bakes the
    commit into $GIT_COMMIT instead (see Dockerfile)."""
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return "unknown"
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def record_config(trial: optuna.Trial, cfg: ExperimentConfig) -> None:
    """Store every numeric config field as a (fixed, single-value) Optuna param, the rest as attrs.

    Names are the flat ones (config.FLAT_KEYS: "lr", "eval_every", ...), the same as before the config
    was split into groups, so old and new trials compare in one dashboard. Params already suggested
    by a tuner (tune.py) are left alone. Point distributions (low == high) keep the dashboard's
    parameter plots numeric.
    """
    for name, v in cfg.to_flat().items():
        if name in trial.params:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            trial.set_user_attr(f"cfg.{name}", list(v) if isinstance(v, tuple) else v)
        elif isinstance(v, int):
            trial.suggest_int(name, v, v)
        else:
            trial.suggest_float(name, v, v, log=name in LOG_SCALE_PARAMS)


def load_run_config(run_dir: str | Path) -> ExperimentConfig | None:
    """The config a run saved: config.yaml, or for runs from before YAML configs config.json (the
    flat PPOConfig, or nested). None if it has neither."""
    run_dir = Path(run_dir)
    if (run_dir / "config.yaml").exists():
        from omegaconf import OmegaConf

        return ExperimentConfig.from_dict(OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml")))
    if (run_dir / "config.json").exists():
        return ExperimentConfig.from_dict(json.loads((run_dir / "config.json").read_text(encoding="utf-8")))
    return None


# Settings a resumed run may change: extending it, and the engine-mismatch escape hatch.
RESUME_MAY_CHANGE = ("run.n_updates", "run.allow_engine_mismatch")


class ConfigMismatchError(RuntimeError):
    """--resume with a config that differs from the one the run was started with."""


def config_diff(old: ExperimentConfig, new: ExperimentConfig) -> dict[str, tuple]:
    """{"group.key": (old value, new value)} for every setting that differs."""
    a, b = old.to_dict(), new.to_dict()
    return {f"{g}.{k}": (a[g][k], b[g][k]) for g in a for k in a[g] if a[g][k] != b[g][k]}


def check_resume_config(run_dir: str | Path, cfg: ExperimentConfig, force: bool = False, log_fn=print) -> dict:
    """Compare cfg with the config run_dir was started with (load_run_config). Raises
    ConfigMismatchError listing the differences, except those in RESUME_MAY_CHANGE, unless force;
    with force it logs them. Returns the differences. A run dir with no saved config passes."""
    saved = load_run_config(run_dir)
    if saved is None:
        return {}
    diff = {k: v for k, v in config_diff(saved, cfg).items() if k not in RESUME_MAY_CHANGE}
    if diff:
        lines = "\n".join(f"  {k}: {old!r} -> {new!r}" for k, (old, new) in sorted(diff.items()))
        if not force:
            raise ConfigMismatchError(
                f"--resume: the config differs from the one {run_dir} was started with:\n{lines}\n"
                "Use the same config (and overrides), or pass --force to continue with the new one."
            )
        if log_fn:
            log_fn(f"warning: --force: resuming {run_dir} with a changed config:\n{lines}")
    return diff


class Run:
    """Context manager around one training run. See the module docstring.

    trial=None: this run creates (and finishes) its own trial in `study_name`.
    trial given (tuning): the caller's study.optimize owns it; `report` can raise TrialPruned.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        name: str | None = None,
        *,
        storage: str | None = None,
        study_name: str = STUDY_NAME,
        trial: optuna.Trial | None = None,
        tensorboard: bool = True,
        resume: bool = False,
    ):
        self.cfg = cfg
        self.name = name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(cfg.run.runs_dir) / self.name
        self.resume = resume
        self.storage = storage or default_storage(cfg.run.runs_dir)
        self.study_name = study_name
        self.trial = trial
        self._owns_trial = trial is None
        self.use_tb = tensorboard
        self.best_value: float | None = None
        self.reported: list[float] = []  # every value passed to report() in this session, in order
        self.last_train_battle_win_rate: float | None = None
        self.writer = None
        self._metrics_file = None
        self.study: optuna.Study | None = None
        self.tracking_errors = 0  # Optuna storage calls that failed (and were skipped)

    # --- context manager -------------------------------------------------------
    def __enter__(self) -> "Run":
        if not self.resume and self.dir.exists() and any(self.dir.iterdir()):
            self.name = f"{self.name}-{datetime.now().strftime('%H%M%S')}"
            self.dir = Path(self.cfg.run.runs_dir) / self.name
        for sub in ("checkpoints", "replays"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(to_yaml(self.cfg), encoding="utf-8")

        if self._owns_trial:
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            self.study = optuna.create_study(
                study_name=self.study_name, storage=self.storage, load_if_exists=True, direction="maximize",
            )
            self.trial = self.study.ask()
        record_config(self.trial, self.cfg)
        for k, v in {
            "run_name": self.name, "run_dir": str(self.dir), "git_commit": _git_commit(),
            "started": datetime.now().isoformat(timespec="seconds"), **engine_stamp(),
        }.items():
            self.trial.set_user_attr(k, v)

        if self.use_tb:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.dir / "tb"))
        self._metrics_file = open(self.dir / "metrics.jsonl", "a", encoding="utf-8")
        self._t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self.set_user_attr("duration_s", round(time.time() - self._t0, 1))
            if exc_type is not None:
                self.set_user_attr("error", f"{exc_type.__name__}: {exc}"[:500])
            if self._owns_trial:
                if exc_type is None:
                    self._safely("tell", self.study.tell, self.trial, self.objective_value())
                elif issubclass(exc_type, optuna.TrialPruned):
                    self._safely("tell", self.study.tell, self.trial, state=optuna.trial.TrialState.PRUNED)
                else:  # crash or KeyboardInterrupt: keep the record, marked FAIL
                    self._safely("tell", self.study.tell, self.trial, state=optuna.trial.TrialState.FAIL)
        finally:
            if self.writer:
                self.writer.close()
            if self._metrics_file:
                self._metrics_file.close()
        return False  # never swallow the exception

    # --- Optuna storage, failure-tolerant -------------------------------------------
    def _safely(self, what: str, fn, *args, **kwargs):
        """fn(*args, **kwargs), or None (plus a warning) if Optuna storage fails. Training must
        not die because the trial was deleted in the dashboard or optuna.db is locked."""
        try:
            return fn(*args, **kwargs)
        except optuna.TrialPruned:
            raise
        except Exception as e:  # noqa: BLE001 -- storage errors are KeyError, sqlalchemy errors, ...
            self.tracking_errors += 1
            log.warning(
                "Optuna %s failed for run '%s' (trial #%s), training continues untracked in Optuna: %s: %s",
                what, self.name, getattr(self.trial, "number", "?"), type(e).__name__, e,
            )
            return None

    def set_user_attr(self, key: str, value) -> None:
        self._safely(f"set_user_attr({key})", self.trial.set_user_attr, key, value)

    # --- logging -----------------------------------------------------------------
    def objective_value(self) -> float:
        """Best reported value (the eval objective); falls back to the battle win rate of the
        last training update's finished games, then 0."""
        for v in (self.best_value, self.last_train_battle_win_rate):
            if v is not None:
                return float(v)
        return 0.0

    def log(self, step: int, metrics: dict[str, float]) -> None:
        # Same quantity as the eval objective (battles won / battles), from training games. Draws
        # aren't tracked in training, so this slightly overstates it. Only used if no eval ran.
        w, l = metrics.get("train/wins"), metrics.get("train/losses")
        if w is not None and l is not None and w + l > 0:
            self.last_train_battle_win_rate = w / (w + l)
        if self.writer:
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, step)
            self.writer.flush()
        self._metrics_file.write(json.dumps({"update": step, "time": round(time.time() - self._t0, 2), **metrics}) + "\n")
        self._metrics_file.flush()

    def report(self, step: int, value: float, prune: bool = False) -> bool:
        """Report the objective (train.OBJECTIVE). Returns True if this is the best so far (tracked
        locally, so best.pt keeps working if Optuna storage fails). With prune=True (tuning)
        raises optuna.TrialPruned when the pruner says so."""
        self._safely("report", self.trial.report, value, step)
        self.reported.append(value)
        best = self.best_value is None or value > self.best_value
        if best:
            self.best_value = value
            self.set_user_attr("best_update", step)
        if prune and self._safely("should_prune", self.trial.should_prune):
            raise optuna.TrialPruned(f"pruned at update {step}")
        return best


def load_runs(storage: str | None = None, study_name: str = STUDY_NAME, runs_dir: str = "runs"):
    """All runs as a pandas DataFrame: value (best eval objective; tuning trials: mean of the last 3), state, params_*, user_attrs_*."""
    study = optuna.load_study(study_name=study_name, storage=storage or default_storage(runs_dir))
    return study.trials_dataframe()


def load_metrics(run_dir: str | Path):
    """A run's per-update metrics (metrics.jsonl) as a DataFrame indexed by update."""
    import pandas as pd

    return pd.read_json(Path(run_dir) / "metrics.jsonl", lines=True).set_index("update")

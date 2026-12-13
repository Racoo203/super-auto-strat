"""Hyperparameter search with Optuna. Every trial is a full tracked training run (see train.py).

    python -m agents.ppo.tune --config configs/tune/ppo-core.yaml --trials 20
    python -m agents.ppo.tune --config configs/tune/ppo-core.yaml --trials 20 run.n_envs=6 run.n_updates=300
    optuna-dashboard sqlite:///runs/optuna.db

The --config file holds each trial's fixed settings (layered like any experiment file, see
agents/ppo/config.py) and a `search:` section: the parameters to vary, by config path, with their
type and range (configs/tune/ppo-core.yaml). `group.key=value` overrides change the fixed settings.
Optuna names each param by its flat name (config.FLAT_KEYS: ppo.lr -> "lr"), as before configs were
YAML, so older trials stay comparable; each trial records the names it searched as user attr
"tuned_params", which `run.py --from-trial` and validate.py copy.

Trials go to study "ppo-tune" by default, separate from plain runs (study "ppo"), so pruning
compares tuning trials with each other. A trial's value is its objective (train.objective_for) averaged
over its last 3 evals (train.FINAL_EVALS): one lucky eval must not win the study. ppo-core.yaml ranks by
battles won against eval.benchmark (eval.objective: battle_win_rate) and plays no other eval games
(eval.benchmark_only); docs/decisions/0007-tuning-objective.md says why.

Rerunning the same command continues the study (load_if_exists) and runs --trials *more* trials.
Keep the search space the same within a study. A study whose trials were scored another way (objective,
benchmark, eval.episodes) is refused: give a new --study. A trial that crashes is marked FAIL and the study
moves on to the next one; Ctrl+C / SIGTERM (docker stop) marks the current trial FAIL and stops.
Interrupted trials are not resumed.

Use a winner for a long run with `python -m agents.ppo.run --config ... --from-trial ppo-tune:<number>`,
ideally after re-checking the top few with several seeds (python -m agents.ppo.validate).
"""

import argparse
import logging
import signal
import sys
from pathlib import Path

import optuna

from ..config import PATH_TO_FLAT, SEARCH_KEY, ConfigError, ExperimentConfig, file_sections, load_config
from ..experiments import default_storage
from ..train import FINAL_EVALS, objective_for, train

DEFAULT_CONFIG = "configs/tune/ppo-core.yaml"
# What trials from before the search space moved to YAML tuned (they have no "tuned_params" attr).
TUNED_PARAMS = ("lr", "entropy_coef", "clip_eps", "gae_lambda", "n_epochs")

log = logging.getLogger(__name__)


def tuned_param_names(trial) -> tuple[str, ...]:
    """The (flat) params a tuning trial searched over: its "tuned_params" attr, or TUNED_PARAMS for
    trials from before the search space moved to YAML."""
    return tuple(trial.user_attrs.get("tuned_params", TUNED_PARAMS))


def load_search_space(path: str | Path) -> dict[str, dict]:
    """{"ppo.lr": {"type": "float", "low": ..., ...}} from the `search:` sections of the config file
    and its defaults (a later file replaces an earlier file's entry for the same path)."""
    space: dict[str, dict] = {}
    for source, section in file_sections(path, SEARCH_KEY):
        if not isinstance(section, dict):
            raise ConfigError(f"{source}: search: expected a mapping of groups")
        for group, params in section.items():
            for key, spec in (params or {}).items():
                dotted = f"{group}.{key}"
                if dotted not in PATH_TO_FLAT:
                    raise ConfigError(f"{source}: search: {dotted} is not a config field")
                space[dotted] = _check_spec(dict(spec or {}), f"{source}: search: {dotted}")
    if not space:
        raise ConfigError(f"{path}: no `search:` section (nothing to tune)")
    return space


def _check_spec(spec: dict, where: str) -> dict:
    kind = spec.get("type")
    if kind in ("float", "int"):
        if "low" not in spec or "high" not in spec:
            raise ConfigError(f"{where}: {kind} needs low and high")
        extra = set(spec) - {"type", "low", "high", "log", "step"}
    elif kind == "categorical":
        if not spec.get("choices"):
            raise ConfigError(f"{where}: categorical needs choices")
        extra = set(spec) - {"type", "choices"}
    else:
        raise ConfigError(f"{where}: type must be float, int or categorical, not {kind!r}")
    if extra:
        raise ConfigError(f"{where}: unknown keys {sorted(extra)}")
    return spec


def suggest(trial: optuna.Trial, space: dict[str, dict]) -> dict:
    """One value per searched param, by flat name. lr-style log params: experiments.LOG_SCALE_PARAMS
    only matters for runs that don't search them."""
    params = {}
    for dotted, spec in space.items():
        name = PATH_TO_FLAT[dotted]
        if spec["type"] == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]),
                                               log=bool(spec.get("log", False)), step=spec.get("step"))
        elif spec["type"] == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]),
                                             log=bool(spec.get("log", False)), step=int(spec.get("step", 1)))
        else:
            params[name] = trial.suggest_categorical(name, list(spec["choices"]))
    return params


def suggest_config(trial: optuna.Trial, base: ExperimentConfig, space: dict[str, dict]) -> ExperimentConfig:
    params = suggest(trial, space)
    trial.set_user_attr("tuned_params", sorted(params))
    return base.with_flat(**params)


def make_objective(base: ExperimentConfig, storage: str, space: dict[str, dict]):
    def objective(trial: optuna.Trial) -> float:
        cfg = suggest_config(trial, base, space)
        result = train(cfg, f"{trial.study.study_name}-{trial.number:03d}", storage=storage, trial=trial, prune=True)
        return result.final_objective or 0.0

    return objective


def scoring_rule(cfg: ExperimentConfig) -> str:
    """What a trial's value means. Values only compare between trials that share it."""
    against = Path(cfg.eval.benchmark).stem if cfg.eval.benchmark else "random teams"
    return f"{objective_for(cfg)}, mean of the last {FINAL_EVALS} evals, {cfg.eval.episodes} games vs {against}"


def check_scoring(study: optuna.Study, cfg: ExperimentConfig) -> None:
    """Record the scoring rule on a study without trials; refuse a study whose trials used another
    one (or none on record: from before the rule was stored, when a value was the single best eval)."""
    rule, found = scoring_rule(cfg), study.user_attrs.get("scoring")
    if found == rule:
        return
    if study.get_trials(deepcopy=False):
        raise SystemExit(f"study {study.study_name!r} has trials scored differently, so their values don't compare.\n"
                         f"  its trials: {found or 'not recorded (the single best eval)'}\n  this config: {rule}\n"
                         "Start a new study with --study <name>.")
    study.set_user_attr("scoring", rule)


def run_trials(study: optuna.Study, objective, n_trials: int) -> None:
    """n_trials trials, one at a time, so that nothing short of Ctrl+C/SIGTERM ends the search.

    catch=(Exception,): a trial whose training raises is marked FAIL and the study goes on.
    The outer try covers what `catch` can't: Optuna's own tell/storage failing after a trial.
    """
    for i in range(n_trials):
        try:
            study.optimize(objective, n_trials=1, catch=(Exception,))
        except Exception as e:  # noqa: BLE001 -- KeyboardInterrupt (BaseException) still stops
            log.warning("tuning trial %d/%d hit a storage error, moving on: %s: %s", i + 1, n_trials, type(e).__name__, e)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="group.key=value", help="change the trials' fixed settings")
    ap.add_argument("--config", default=DEFAULT_CONFIG, metavar="YAML", help=f"fixed settings + search space (default {DEFAULT_CONFIG})")
    ap.add_argument("--trials", type=int, default=20, help="trials to run now (added to the study's existing ones)")
    ap.add_argument("--study", default="ppo-tune")
    ap.add_argument("--storage", default=None, help="default sqlite:///<run.runs_dir>/optuna.db")
    args = ap.parse_intermixed_args(argv)

    try:
        base = load_config(args.config, args.overrides)  # without the search: section
        space = load_search_space(args.config)
    except ConfigError as e:
        raise SystemExit(f"config: {e}") from None
    ignored = sorted({o.split("=", 1)[0] for o in args.overrides} & set(space))
    if ignored:
        print(f"warning: overrides of searched params have no effect (the search sets them): {ignored}")
    storage = args.storage or default_storage(base.run.runs_dir)
    study = optuna.create_study(
        study_name=args.study, storage=storage, load_if_exists=True, direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=base.eval.every * 2),
    )
    check_scoring(study, base)
    from .run import _raise_keyboard_interrupt

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)  # docker stop: mark the trial FAIL, save latest.pt
    print(f"tuning {', '.join(space)} ({args.config}); study {args.study!r} in {storage}")
    run_trials(study, make_objective(base, storage, space), args.trials)
    try:
        print(f"best: trial #{study.best_trial.number}, {study.best_value:.2%} with {study.best_params}")
    except ValueError:  # no completed trial yet
        print("no completed trials yet")


if __name__ == "__main__":  # required on Windows: async envs spawn subprocesses
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; the running trial is marked FAIL. Rerun the same command to continue the study.", file=sys.stderr)
        sys.exit(130)

"""Run a fixed list of config variants, each with several seeds, one after another.

    python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml --dry-run    # list the runs
    python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml
    python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml --only simba-256x2 --seeds 1
    python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml run.n_updates=2000

tune.py samples parameters; this runs exactly what the file lists. The --config file holds every
run's fixed settings (layered like any experiment file, see agents/ppo/config.py) and a `sweep:`
section:

    sweep:
      seeds: [1, 2, 3]
      variants:
        small: {run: {hidden: [256, 256]}}      # name -> config keys, on top of the fixed settings
        large: {run: {hidden: [2048, 1024]}}

`group.key=value` overrides change the fixed settings of every run; a key that a variant sets can't
be overridden (the variants would no longer differ).

Runs are named <config file>-<variant>-s<seed>, go to Optuna study "ppo-sweep", and resume: rerun the
same command after an interruption and finished runs are skipped, unfinished ones continue. A run
that crashes is reported and the sweep moves on. If the settings changed since a run was started, the
sweep refuses to mix them (raising run.n_updates to extend the runs is fine).
"""

import argparse
import logging
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

from ..config import SWEEP_KEY, ConfigError, ExperimentConfig, _check, config_layers, file_sections, merge_layers
from ..experiments import ConfigMismatchError, check_resume_config, default_storage
from ..train import train

SWEEP_STUDY = "ppo-sweep"
log = logging.getLogger(__name__)


@dataclass
class SweepRun:
    variant: str
    seed: int
    name: str
    cfg: ExperimentConfig

    @property
    def dir(self) -> Path:
        return Path(self.cfg.run.runs_dir) / self.name

    def done(self) -> bool:
        from .run import _completed_update

        return _completed_update(self.dir) >= self.cfg.run.n_updates - 1


def plan(path: str | Path, overrides=(), only=None, seeds=None) -> list[SweepRun]:
    """Every run of the sweep file, variant by variant. `only`: just these variants; `seeds`: instead
    of the file's. Raises ConfigError for a bad file, variant name or override."""
    spec: dict = {}
    for source, section in file_sections(path, SWEEP_KEY):
        extra = set(section) - {"seeds", "variants"} if isinstance(section, dict) else {"(not a mapping)"}
        if extra:
            raise ConfigError(f"{source}: sweep: expected seeds and variants, got {sorted(extra)}")
        spec.update(section)
    variants, seeds = spec.get("variants") or {}, list(seeds or spec.get("seeds") or [])
    if not variants or not seeds:
        raise ConfigError(f"{path}: a sweep needs a `sweep:` section with variants and seeds")
    unknown = set(only or ()) - set(variants)
    if unknown:
        raise ConfigError(f"no variant {sorted(unknown)} in {path}; known: {list(variants)}")

    swept = {f"{g}.{k}" for v in variants.values() for g, keys in (v or {}).items() for k in keys} | {"run.seed"}
    clash = sorted(swept & {o.split("=", 1)[0] for o in overrides})
    if clash:
        raise ConfigError(f"the sweep sets {clash} itself: use --only / --seeds, or edit {path}")

    files, over = config_layers(path), config_layers(None, overrides)
    runs = []
    for variant, keys in variants.items():
        if only and variant not in only:
            continue
        for seed in seeds:
            where = f"{path}: variant {variant}"
            cfg = merge_layers([*files, (where, _check(keys or {}, where)), *over,
                                ("seed", {"run": {"seed": int(seed)}})])
            runs.append(SweepRun(variant, int(seed), f"{Path(path).stem}-{variant}-s{seed}", cfg))
    return runs


def sweep(runs: list[SweepRun], storage: str, *, config: str = "", dry_run: bool = False, log_fn=print) -> list[str]:
    """Train every run that isn't finished. Returns the names of those that crashed."""
    if not dry_run:
        for r in runs:  # before training anything
            check_resume_config(r.dir, r.cfg)
    failed = []
    for i, r in enumerate(runs, 1):
        done = r.done()
        log_fn(f"[{i}/{len(runs)}] {r.name}: {r.cfg.run.arch} {list(r.cfg.run.hidden)}, "
               f"{r.cfg.run.n_updates * r.cfg.batch_size:,} env steps: {'done' if done else 'todo'}")
        if dry_run or done:
            continue
        try:
            train(r.cfg, r.name, storage=storage, resume=True, study_name=SWEEP_STUDY, log_fn=log_fn,
                  user_attrs={"sweep": config, "variant": r.variant}, log_every=max(1, r.cfg.eval.every))
        except Exception as e:  # noqa: BLE001 -- one broken run shouldn't stop the others
            failed.append(r.name)
            log.warning("sweep run %s crashed, moving on: %s: %s", r.name, type(e).__name__, e)
    return failed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="group.key=value", help="change every run's fixed settings")
    ap.add_argument("--config", required=True, metavar="YAML", help="sweep file, e.g. configs/sweeps/capacity.yaml")
    ap.add_argument("--only", nargs="+", metavar="VARIANT", help="run just these variants")
    ap.add_argument("--seeds", type=int, nargs="+", help="instead of the file's seeds (put group.key=value overrides before --seeds and --only)")
    ap.add_argument("--dry-run", action="store_true", help="list the runs; train nothing")
    ap.add_argument("--storage", default=None, help="default sqlite:///<run.runs_dir>/optuna.db")
    args = ap.parse_intermixed_args(argv)
    try:
        runs = plan(args.config, args.overrides, args.only, args.seeds)
    except ConfigError as e:
        raise SystemExit(f"config: {e}") from None
    from .run import _raise_keyboard_interrupt

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        storage = args.storage or ("" if args.dry_run else default_storage(runs[0].cfg.run.runs_dir))
        failed = sweep(runs, storage, config=args.config, dry_run=args.dry_run)
    except ConfigMismatchError as e:
        raise SystemExit(str(e)) from None
    if failed:
        raise SystemExit(f"{len(failed)} of {len(runs)} runs crashed: {', '.join(failed)}. Rerun to retry them.")


if __name__ == "__main__":  # required: async envs spawn subprocesses (see core/envs.py)
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; rerun the same command to continue (finished runs are skipped)", file=sys.stderr)
        sys.exit(130)

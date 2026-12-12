"""Launch one long PPO training run from a terminal, not a notebook, so it can run for hours
unattended and be resumed if it's interrupted (crash, OOM, laptop sleep, closed terminal).

    E=configs/experiments/baseline-selfplay.yaml
    python -m agents.ppo.run --config $E --name final
    python -m agents.ppo.run --config $E --name final --resume             # after a crash/interrupt
    python -m agents.ppo.run --config $E --name final --from-trial ppo-tune:7   # tuned params
    python -m agents.ppo.run --config $E --name final ppo.lr=1e-4 run.n_updates=8000
    python -m agents.ppo.run --config $E --name next "selfplay.ghosts_from=[runs/final]"
    python -m agents.ppo.run --config $E --name ft run.init_from=runs/student/checkpoints/best.pt
    python -m agents.ppo.run --config $E --print-config                    # show the resolved config

Everything it writes goes to runs/<name>/ (see train.py's module docstring for the layout),
including the resolved config as runs/<name>/config.yaml.

Settings, lowest to highest precedence (agents/ppo/config.py): the dataclass defaults, the files in
the --config file's `defaults:` list, the --config file itself, --from-trial (the tuned params of
that Optuna trial), then `group.key=value` overrides. So `--from-trial ppo-tune:7 ppo.lr=1e-4` takes
trial 7's params except lr. With run.init_from set, the network (run.arch, run.hidden, run.shared_trunk) comes from
that checkpoint unless some layer sets it. Without --config: the defaults plus the overrides.

Server use (see deploy/README.md): always pass --resume. With no checkpoint yet it starts fresh,
after a crash/reboot it continues, and once the run has reached run.n_updates it exits immediately,
so a supervisor (Docker restart policy, systemd) can relaunch the same command blindly. --resume
compares the config with the run's saved config.yaml and refuses to continue if anything but
run.n_updates (extending the run) or run.allow_engine_mismatch changed; --force continues anyway.
SIGTERM (docker stop, systemctl stop, shutdown) is handled like Ctrl+C: latest.pt is saved first.
"""

import argparse
import signal
import sys
from pathlib import Path

import torch

from ..config import ConfigError, ExperimentConfig, config_layers, layers_set, merge_layers, to_yaml
from ..experiments import ConfigMismatchError, check_resume_config
from ..train import objective_for, train

# The per-field flags run.py had before YAML configs, and the key that replaces each one.
OLD_FLAGS = {
    "--updates": "run.n_updates", "--lr": "ppo.lr", "--entropy-coef": "ppo.entropy_coef",
    "--clip-eps": "ppo.clip_eps", "--gae-lambda": "ppo.gae_lambda", "--n-epochs": "ppo.n_epochs",
    "--n-envs": "run.n_envs", "--n-policies": "selfplay.n_policies", "--seed": "run.seed",
    "--eval-every": "eval.every", "--eval-episodes": "eval.episodes", "--checkpoint-every": "run.checkpoint_every",
    "--keep-checkpoints": "run.keep_checkpoints", "--ghost-frozen-prob": "selfplay.ghost_frozen_prob",
    "--log-rollouts-every": "run.log_rollouts_every", "--arch": "run.arch", "--init-from": "run.init_from",
    "--benchmark": "eval.benchmark", "--opponent": "selfplay.opponent", "--hidden": "run.hidden",
    "--ghosts-from": "selfplay.ghosts_from", "--runs-dir": "run.runs_dir", "--params-json": "a --config YAML file",
}


def parser(description: str | None = __doc__) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="group.key=value",
                    help="config overrides, e.g. ppo.lr=1e-4 run.n_updates=8000 'run.hidden=[512,256]'")
    ap.add_argument("--config", metavar="YAML", help="experiment file, e.g. configs/experiments/baseline-selfplay.yaml")
    ap.add_argument("--name", default=None, help="run name (-> runs/<name>/); default: a timestamp")
    ap.add_argument("--resume", action="store_true", help="continue runs/<name>/checkpoints/latest*.pt")
    ap.add_argument("--force", action="store_true",
                    help="with --resume: continue even if the config differs from the run's saved config.yaml")
    ap.add_argument("--from-trial", metavar="STUDY:NUMBER", help="use the tuned params of this Optuna trial, e.g. ppo-tune:7")
    ap.add_argument("--storage", default=None, help="Optuna storage for --from-trial (default sqlite:///<run.runs_dir>/optuna.db)")
    ap.add_argument("--allow-engine-mismatch", action="store_true",
                    help="same as run.allow_engine_mismatch=true: load checkpoints / ghost pools from a different "
                         "engine version with a warning instead of refusing them")
    ap.add_argument("--print-config", action="store_true", help="print the resolved config as YAML and exit")
    return ap


def parse_args(argv=None, description: str | None = __doc__) -> argparse.Namespace:
    argv = sys.argv[1:] if argv is None else list(argv)
    for a in argv:
        flag = a.split("=", 1)[0]
        if flag in OLD_FLAGS:
            raise SystemExit(f"{flag} is gone: configs are YAML now. Use {OLD_FLAGS[flag]}=<value> "
                             "(see docs/training.md)")
    return parser(description).parse_intermixed_args(argv)


def trial_params(spec: str, storage: str) -> dict:
    """The tuned hyperparameters of trial `study:number` (flat names, config.FLAT_KEYS)."""
    import optuna

    from .tune import tuned_param_names

    study_name, sep, number = spec.rpartition(":")
    if not sep or not study_name or not number.isdigit():
        raise SystemExit(f"--from-trial expects STUDY:NUMBER (e.g. ppo-tune:7), got {spec!r}")
    try:
        study = optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        raise SystemExit(f"--from-trial: no study {study_name!r} in {storage}") from None
    matches = [t for t in study.get_trials(deepcopy=False) if t.number == int(number)]
    if not matches:
        raise SystemExit(f"--from-trial: study {study_name!r} has no trial #{number}")
    t = matches[0]
    names = tuned_param_names(t)
    params = {k: t.params[k] for k in names if k in t.params}
    if not params:
        raise SystemExit(f"--from-trial: trial {spec} has none of the tuned params {names}")
    value = "n/a" if t.value is None else f"{t.value:.3f}"
    print(f"hyperparameters from {spec} ({t.state.name}, value {value}): {params}")
    return params


def checkpoint_network(path: str) -> dict:
    """The arch, hidden sizes and trunk sharing a checkpoint was trained with, so run.init_from builds a network
    its weights fit."""
    if not Path(path).exists():
        raise SystemExit(f"run.init_from: no checkpoint at {path}")
    cfg = ExperimentConfig.from_dict(torch.load(path, map_location="cpu", weights_only=False).get("cfg", {}))
    return {"arch": cfg.run.arch, "hidden": list(cfg.run.hidden), "shared_trunk": cfg.run.shared_trunk}


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    """Defaults < the run.init_from checkpoint's network < --config's defaults < --config < --from-trial < overrides."""
    from ..experiments import default_storage

    overrides = list(args.overrides)
    if args.allow_engine_mismatch:
        overrides.append("run.allow_engine_mismatch=true")
    try:
        layers = config_layers(args.config, overrides)
        if args.from_trial:
            runs_dir = merge_layers(layers).run.runs_dir
            params = trial_params(args.from_trial, args.storage or default_storage(runs_dir))
            layers = config_layers(args.config, overrides, trial_params=params)
        cfg = merge_layers(layers)
        if cfg.run.init_from:
            net = {k: v for k, v in checkpoint_network(cfg.run.init_from).items() if not layers_set(layers, f"run.{k}")}
            if net:
                cfg = merge_layers([("run.init_from checkpoint", {"run": net}), *layers])
    except ConfigError as e:
        raise SystemExit(f"config: {e}") from None
    return cfg


def main(argv=None) -> None:
    launch(parse_args(argv), train)


def launch(args: argparse.Namespace, train_fn) -> None:
    """What the command does once its arguments are parsed: resolve the config, check a resume, train.
    train_fn: agents.ppo.train.train, or another trainer with its arguments (agents/dqn/run.py)."""
    cfg = build_config(args)
    if args.print_config:
        print(to_yaml(cfg), end="")
        return
    run_dir = Path(cfg.run.runs_dir) / args.name if args.name else None
    if args.resume and run_dir is not None:
        try:
            check_resume_config(run_dir, cfg, force=args.force)
        except ConfigMismatchError as e:
            raise SystemExit(str(e)) from None
        if _completed_update(run_dir) >= cfg.run.n_updates - 1:
            print(f"run '{args.name}' already reached {cfg.run.n_updates} updates; nothing to do")
            return
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    attrs = {k: v for k, v in (("params_from_trial", args.from_trial), ("config_file", args.config),
                               ("overrides", " ".join(args.overrides))) if v}
    result = train_fn(cfg, args.name, resume=args.resume, user_attrs=attrs)
    print(f"done: {result.run_name} -> {result.run_dir}  (best {objective_for(cfg)}: {result.best_objective})")


def _completed_update(run_dir: Path) -> int:
    """Last update saved in run_dir's latest.pt, or -1 if there is none."""
    path = run_dir / "checkpoints" / "latest.pt"
    if not path.exists():
        return -1
    return int(torch.load(path, map_location="cpu", weights_only=False)["update"])


def _raise_keyboard_interrupt(signum, frame) -> None:
    # Python's default SIGTERM kills the process without unwinding, skipping train()'s `finally`
    # (final latest.pt save, Optuna trial marked FAIL). Turn it into a normal Ctrl+C instead.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # a second SIGTERM kills outright
    raise KeyboardInterrupt(f"received signal {signum}")


if __name__ == "__main__":  # required: async envs spawn subprocesses (see core/envs.py)
    try:
        main()
    except KeyboardInterrupt:
        print("interrupted; latest checkpoint saved, relaunch with --resume", file=sys.stderr)
        sys.exit(130)

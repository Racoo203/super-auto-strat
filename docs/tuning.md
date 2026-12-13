# Hyperparameter tuning

[← Documentation home](../README.md#documentation)

The workflow: **search** (`make tune`) → **validate** the top few with more seeds
(`make validate`) → **launch** the winner as a long run (`EXTRA_ARGS=--from-trial ...`). Every
command runs on the server, in `<repo-dir>`.

## Studies

All studies live in `runs/optuna.db`:

| Study | Written by | One trial is |
|---|---|---|
| `ppo` | `run.py` / `train()` / `make up` | one launch of a run (each restart opens a new trial) |
| `ppo-tune` | `make tune` (`agents/ppo/cli/tune.py`) | one tuning trial, run name `ppo-tune-NNN` |
| `ppo-validate` | `make validate` (`agents/ppo/evaluation/validate.py`) | one seeded rerun, run name `val-ppo-tune-tNNN-sS` |

They are kept separate so that the pruner only compares tuning trials with each other.

## The objective

A trial's value is its **`eval/bench/battle_win_rate`, averaged over its last 3 evals**: the share of
battles won against the benchmark, a frozen pool of scripted-bot teams
([benchmarks/README.md](../benchmarks/README.md)). `configs/base.yaml` sets `benchmarks/bench-v1.jsonl`, and
`configs/tune/ppo-core.yaml` adds:

```yaml
eval:
  objective: battle_win_rate  # short trials win almost no whole games against the benchmark
  benchmark_only: true        # skip the games that don't count towards the value
```

Normal runs are still ranked by games won, `eval/bench/win_rate` ([ADR 0002](decisions/0002-objective.md)).
[ADR 0007](decisions/0007-tuning-objective.md) says why tuning differs. `best.pt` follows a trial's single best
eval, so its score can be higher than the trial's value.

Values only compare between trials scored the same way, so a study records its objective, benchmark and
`eval.episodes`. `tune` refuses to continue a study scored differently, or one from before this was recorded:
give it a new `--study`.

Without a benchmark (then also set `eval.benchmark_only=false`) the score is `eval/battle_win_rate`: battles
won ÷ battles fought in the evaluation games against random teams. Training warns about it.
Random teams are weak: the scripted `greedy` bot wins 0.83 of its battles against them, so this
objective saturates as well.

History of the random-team objective:

The old objective was `eval/win_rate`, the share of whole games won. It saturates: against random
teams it sits at 0.9–1.0 from about update 175 onward. At p = 0.9 with 20 games its standard error
is about 0.07, so trials couldn't be told apart, and `best.pt` stopped updating once a run hit 1.0.
`eval/battle_win_rate` keeps improving after that. Evaluations are also larger now
(`eval.episodes` 200, up from 20), which makes the objective less noisy.

Runs started before this change (e.g. `server-selfplay-01`) have `eval/win_rate` as their Optuna
value. Compare them with new runs through the `eval/battle_win_rate` curve in TensorBoard (logged
by both), not by the Optuna value.

## 1. Search: `make tune`

```bash
make stop          # train must not be running: tune shares the GPU and the CPU env workers
make tune          # starts container sas-tune in the background (plus the dashboards)
make tune-logs     # follow it (Ctrl+C stops following, not tuning)
make tune-stop     # graceful stop: the running trial is marked FAIL and saves its latest.pt
```

- The trials' settings and the search space come from `TUNE_CONFIG` in `.env` (default
  `configs/tune/ppo-core.yaml`). Arguments come from `TUNE_ARGS`, e.g. `TUNE_ARGS=--trials 20`.
  `make tune` passes `run.n_envs=$N_ENVS`. Other arguments: `group.key=value` overrides of the
  fixed settings (e.g. `run.n_updates=300 eval.every=25`), `--study`, `--storage`
  (`python -m agents.ppo.tune --help`). The old `--updates`, `--eval-every`, `--eval-episodes`,
  `--n-envs`, `--seed` and `--benchmark` flags are now `run.n_updates`, `eval.every`,
  `eval.episodes`, `run.n_envs`, `run.seed` and `eval.benchmark`.
- `configs/tune/ppo-core.yaml` runs 200 updates per trial with an eval every 20, and searches
  `ppo.lr` (1e-5–1e-3, log scale), `ppo.entropy_coef` (0–0.05), `ppo.clip_eps` (0.1–0.3),
  `ppo.gae_lambda` (0.9–0.99) and `ppo.n_epochs` (2–8).
- **The search space** is the file's `search:` section, by config path:

  ```yaml
  search:
    ppo:
      lr: {type: float, low: 1.0e-5, high: 1.0e-3, log: true}
      n_epochs: {type: int, low: 2, high: 8}
    selfplay:
      opponents: {type: categorical, choices: [others, all]}
  ```

  `type` is `float`, `int` or `categorical`; `log` and `step` are optional. `search:` sections in
  files listed under `defaults:` are merged too, and a later file replaces an entry for the same
  path. Optuna names each param by its flat name (`ppo.lr` → `lr`), as before the configs moved to
  YAML, so older trials stay comparable. Each trial records the names it searched as the user attr
  `tuned_params`; `--from-trial` and `make validate` copy exactly those. Keep the search space the
  same within one study, or start a new `--study`. Write floats with a decimal point (`1.0e-5`).
- **Pruning.** `MedianPruner`: after 3 complete trials, a trial whose objective falls below the
  median of earlier trials at the same update is stopped early (marked PRUNED). There's no pruning
  in the first `2 × eval.every` updates.
- **Rerunning continues the study.** `make tune` again with the same study name loads it
  (`load_if_exists`) and runs `--trials` **more** trials, using everything learned so far.
- **Failures.** A trial that crashes is marked FAIL and the search moves on to the next trial. An
  Optuna storage error doesn't end the search either. Interrupted trials are not resumed. They
  stay FAIL and the next run starts a new trial.
- `make up` refuses to start while `sas-tune` or `sas-validate` is running, and `make tune` refuses
  while `train` is running.
- Rough cost on the server: 200 updates at ~1.6 s (≈ 5 min) plus 10 evals of 200 games. Check the real
  timings of the first trial in `make tune-logs` before adding more. Don't tune on a laptop CPU: there a
  full trial was on course for about 90 min (with the old 600-game evals).
- **Keep `N_ENVS` the same** for tuning, validation and the final run. It sets the batch size
  (`n_envs × n_steps`), which `lr` and `n_epochs` depend on, and `--from-trial` doesn't copy it.

## 2. Validate the top configs: `make validate`

Tuning trials are single-seed (seed 0) and short (200 updates), so the top of the leaderboard is
partly luck. Before committing to a multi-hour run, rerun the best few for longer with other seeds:

```bash
make validate         # VALIDATE_ARGS=--top 3 --seeds 1 2 3 --updates 500 by default
make validate-logs    # per-run progress, then the summary table
make validate-stop    # graceful stop; `make validate` again continues where it stopped
```

This takes the top `--top` COMPLETE trials of `--study` (default `ppo-tune`) and trains each one
with every seed in `--seeds`. Runs that already finished are skipped and unfinished ones resume.
Each run takes its fixed settings from `--config` (`make validate` passes `TUNE_CONFIG`, so they
match the trials'; its `search:` section is ignored), then `--updates` (default 500), then any
`group.key=value` overrides (put them before `--seeds`), then the trial's tuned params and the
seed.
The table at the end ranks configs by the mean, over seeds, of each run's **last 3 evals** (less
luck-driven than the single best eval), with the standard deviation and the best eval
(illustrative numbers):

```
eval/bench/battle_win_rate: mean of each run's last 3 evals, then mean ± std over seeds
      t007  ppo-tune:7       0.842 ± 0.012   (best eval 0.861, 3/3 seeds)
      t012  ppo-tune:12      0.829 ± 0.031   (best eval 0.858, 3/3 seeds)
   default  default          0.801 ± 0.018   (best eval 0.823, 3/3 seeds)

launch it: EXTRA_ARGS=--from-trial ppo-tune:7   (in .env, with a new RUN_NAME)
```

Pass the study's name if it isn't `ppo-tune`, as `.env.example` does. `--baseline` adds the config without
tuned params (the dataclass defaults for the searched ones) as a reference row. It is worth its 3 extra
runs: it shows whether tuning beat the defaults at all. To see
the plan and the summary so far without training anything, run
`make shell`, then `python -m agents.ppo.validate --dry-run` (with the same flags).

Pick a config that is ahead by more than about one standard deviation. If the top two overlap,
prefer the lower std, or the one closer to the defaults. 3 configs × 3 seeds × 500 updates is 9
runs of roughly 15 min training plus 20 evals each: plan for an evening (4–5 h), or use
`--seeds 1 2` / `--top 2` to halve it.

Doing it by hand instead works too: one run per (trial, seed),
`python -m agents.ppo.run --config configs/tune/ppo-core.yaml --name val-t7-s1 --from-trial ppo-tune:7 run.n_updates=500 run.seed=1`
(`run.py` ignores the `search:` section).

## 3. Launch the final run with the tuned params

Edit `.env`: give it a **new** `RUN_NAME` (a new name means a fresh run, not a resume of the
baseline) and put the trial in `EXTRA_ARGS`:

```ini
RUN_NAME=server-tuned-01
CONFIG=configs/experiments/baseline-selfplay.yaml
EXTRA_ARGS=--from-trial ppo-tune:7
```

Then `make up` and `make logs`. The first lines show
`hyperparameters from ppo-tune:7 (COMPLETE, value 0.861): {...}`. Other ways to set them:

```ini
# overrides (they win over --from-trial if you combine them)
EXTRA_ARGS=ppo.lr=1.3e-4 ppo.entropy_coef=0.021 ppo.clip_eps=0.17 ppo.gae_lambda=0.94 ppo.n_epochs=6
```

or, best for a run you want to repeat, write the values into a new experiment file (e.g.
`configs/experiments/tuned-01.yaml` with `defaults: [baseline-selfplay.yaml]` and a `ppo:` group)
and point `CONFIG` at it.

No quotes in `.env`. Compose passes the value to `run.py` as-is. `--from-trial` reads
`runs/optuna.db` on every (re)start, so **don't delete that trial or study** while the run is
going: the next restart would fail to find it. If you need to prune the database, move the values
into the experiment file first: the saved `runs/<run>/config.yaml` has them, and `--resume` accepts
the same values from a file.

# 0007. Tuning ranks trials by battles won, averaged over the last evals

Status: Accepted (branch `train/tuning-objective`). It refines [0002](0002-objective.md) for tuning
trials only.

## Context

A tuning trial's value was its single best `eval/bench/win_rate`, like a normal run's. For trials of 200
updates that ranks badly and costs a lot. The first trial of a study on a laptop CPU (seed 0, `lr` 9.4e-4,
200 games per eval) showed it:

| Update | 19 | 39 | 59 | 79 | 99 |
|---|---|---|---|---|---|
| Games won | 0.055 | 0.005 | 0.115 | 0.045 | 0.045 |
| Battles won | 0.342 | 0.291 | 0.411 | 0.359 | 0.375 |

- **The best eval rewards spikes.** This trial would have been ranked at 0.115, while its other evals average
  0.04. The policy itself moves that much between evals, so more games per eval don't fix it.
- **Games won is near its floor.** A policy this young wins almost no whole games against the benchmark, so
  poor configs all score about 0.
- **Two thirds of the eval games didn't count.** An eval played 600 games, 200 of them against the benchmark.
  Evals took 73% of the time over that trial's first 119 updates.

## Decision

- `eval.objective` picks the benchmark score a run is ranked by: `win_rate` (default, as in 0002) or
  `battle_win_rate` (`objective_for`, `agents/ppo/train.py:109`).
- `eval.benchmark_only` skips the games against random teams, the ghost pool and other policies.
- `configs/tune/ppo-core.yaml` sets `battle_win_rate` and `benchmark_only: true`. `validate.py` reads the
  same file, so it ranks the same way.
- A trial's value is the mean of its last 3 evals (`FINAL_EVALS`, `agents/ppo/train.py:106`), the
  average the validation table already used.
- A study records how its trials are scored: objective, benchmark and `eval.episodes`. `tune.py` refuses to add
  trials scored another way (`check_scoring`, `agents/ppo/cli/tune.py:128`).

Normal runs don't change: they are ranked by games won, play every eval, and `best.pt` follows the best eval.

## Consequences

- Studies from before this change can't be continued. Start a new one with `--study`.
- Battles won is a proxy for games won. Before the long run, compare the validated configs on
  `eval/bench/win_rate` too, which is still logged.
- Tuning and validation runs log no `eval/*` against random teams, no `eval/vs_ghosts/*`, and save no replays
  of those games. `eval.benchmark_only=false` brings them back.
- The pruner still compares single evals: a trial's best so far against the median of the finished trials at
  that update. A lucky eval can keep a weak trial running, but no longer gives it a high value.

# 0002. The objective is the game win rate against a fixed benchmark

Status: Accepted. Revised in `eval/benchmark-objective`. Until then the objective was the battle
win rate against random teams. That objective is still used when no benchmark is set.
[0007](0007-tuning-objective.md) changes the score for tuning trials only.

## Context

One number has to rank checkpoints (`best.pt`) and Optuna trials. Candidates:

- `train/*` from self-play games: drifts toward 50% because the agent plays its own ghosts
  ([0001](0001-ghost-self-play.md)).
- `eval/win_rate`, whole games won vs random teams: saturates at ~1.0 early on, so it can't rank
  runs.
- `eval/battle_win_rate`, battles won vs random teams on fixed seeds. This was the objective until
  `eval/benchmark-objective`. It keeps improving after `eval/win_rate` saturates. But random teams
  are a weak opponent: the scripted `greedy` bot wins every game against them and 0.83 of its
  battles ([metrics.md](../metrics.md#scripted-bots-vs-random-teams)). So it saturates too, and it
  says nothing about play against strong teams.
- A fixed set of strong teams. The run's own ghost pool keeps changing, so it can't rank anything
  across runs. Imported ghosts (`eval/vs_imported/*`) can, but only for runs that happen to import
  the same pool.

## Decision

A **benchmark** is a frozen ghost pool, built once and never edited
(`agents/ppo/evaluation/benchmark.py`, [benchmarks/README.md](../../benchmarks/README.md)). `bench-v1` holds
every team that the scripted bots `greedy`, `stacker` and `buy_one` fought with over 500 games
each.

With a benchmark file set (`eval.benchmark`, which `configs/base.yaml` sets), policy 0 plays `eval.episodes` (default 200)
games against the benchmark at every eval. Every battle is against one of its ghosts
(`GhostOpponent(pool, frozen_prob=1.0)`), and the seeds are fixed and the same for every run. The
objective is **`eval/bench/win_rate`, the share of games won** (`BENCH_OBJECTIVE`,
`agents/ppo/train.py:100`; `objective_for`, `agents/ppo/train.py:109`). It is reported to Optuna as
the trial value, and `best.pt` follows it (`agents/ppo/train.py:452`).

- Games won, not battles won: a game is the unit of success. Against strong ghosts the game win
  rate is far from saturation (`greedy` wins 0.765 of `bench-v1` games, `buy_one` none). The
  battle win rate per round bucket (`eval/bench/battle_win_rate/r1-4`, `r5-8`, `r9+`) is logged
  alongside, to show where games are lost.
- `eval/*` against random teams is still logged as a sanity floor.
- Without a benchmark, the objective falls back to `eval/battle_win_rate` (`LEGACY_OBJECTIVE`,
  `agents/ppo/train.py:103`), with a warning.
- A benchmark is valid only for the engine it was built under. Training refuses one from another
  engine version or fingerprint, even with `--allow-engine-mismatch`.

Definitions are in [metrics.md](../metrics.md#evalbench-policy-0-vs-the-benchmark-the-objective).

## Consequences

- Runs that use the same benchmark file are comparable, across seeds and over time, as long as
  `eval.episodes` is the same. The Optuna trial attrs `objective` and `benchmark_name` say which
  number a trial's value is.
- Optuna values from before this change, and from runs without a benchmark, are battle win rates
  vs random teams. Don't compare them with benchmark values.
- An engine change invalidates every benchmark. Build a new file for the new engine, with
  `python -m agents.ppo.benchmark build`.
- When policies beat `bench-v1` reliably, add a harder tier (for example with checkpoint ghosts,
  `build --checkpoint`) in a new file. Never edit an existing benchmark.
- Evals cost more. At the 200-game default, a self-play eval plays 600 games: against random teams,
  against the live pool and against the benchmark.

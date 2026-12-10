# Benchmarks

Fixed ghost pools that training runs are measured against (`eval.benchmark`, see
[docs/metrics.md](../docs/metrics.md) and [decision 0002](../docs/decisions/0002-objective.md)).
Each file is a GhostPool file whose header records the engine version and its contents.

Rules: a benchmark is **never edited in place**; a new tier gets a new file, built with
`python -m agents.ppo.benchmark build`. A benchmark is valid only for the engine it was built
under: training refuses one from another engine version.

Use one in training with `eval.benchmark: benchmarks/bench-v1.jsonl` in a config file
(`configs/base.yaml` sets it) or the override `eval.benchmark=benchmarks/bench-v1.jsonl`. Inspect
one with `python -m agents.ppo.benchmark info <file>`. Score a bot or checkpoint against it with
`python -m agents.ppo.benchmark eval <file> bot:greedy` (or a checkpoint path / run dir).

## Reference scores

Scores from `python -m agents.ppo.benchmark eval <file> bot:<name> --episodes 200`. The benchmark
games always use the seeds 10000..10199. Win rate is the share of games won, which is the
objective. Battle win rates are pooled over games, with draws counted as non-wins.

| Benchmark | Player | Win rate (objective) | Battles won | Rounds 1–4 | Rounds 5–8 | Rounds 9+ | Mean rounds |
|---|---|---|---|---|---|---|---|
| bench-v1 | bot:greedy | 0.765 | 0.669 | 0.626 | 0.635 | 0.730 | 13.1 |
| bench-v1 | bot:stacker | 0.535 | 0.584 | 0.614 | 0.573 | 0.570 | 13.4 |
| bench-v1 | bot:buy_one | 0.000 | 0.130 | 0.089 | 0.186 | 0.080 | 8.0 |

A policy that beats `greedy` here plays better than the best scripted bot against these teams.
`bench-v1` holds bot teams only, so it is the weakest tier. A later tier can add checkpoint ghosts
with `build --checkpoint`.

## Files

`build` appends one row per new file to this table, so keep the table last.

| File | Name | Engine (version, fingerprint) | Contents | Ghosts | Built |
|---|---|---|---|---|---|
| `bench-v1.jsonl` | bench-v1 | 3, `2fa33cbbfa98` | bot:greedy (500 games, seed 0), bot:stacker (500 games, seed 0), bot:buy_one (500 games, seed 0) | 17528 | 2026-12-09 |

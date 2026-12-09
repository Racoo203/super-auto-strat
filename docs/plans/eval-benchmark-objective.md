## 7. Benchmark objective — `eval/benchmark-objective`

Depends on: 6.

```text
Replace the evaluation objective (currently eval/battle_win_rate vs random teams, OBJECTIVE in agents/ppo/train.py) with a fixed benchmark.
1. scripts or a CLI agents/ppo/benchmark.py build --out benchmarks/bench-v1.jsonl: combines ghosts from the scripted bots (agents/baselines, about 500 games each) and, optionally, from given checkpoints via evaluate.ghosts_from. Records the engine version and its contents in a header and in benchmarks/README.md. Benchmarks are never edited in place; new tiers get new files.
2. PPOConfig: benchmark: str = '' and eval_episodes default 200. When set, train.py evaluates policy 0 against it with GhostOpponent(pool, frozen_prob=1.0) on fixed seeds, logging eval/bench/* (same keys as summarize_records) plus battle win rate by round bucket (1-4, 5-8, 9+).
3. OBJECTIVE becomes eval/bench/win_rate (games won) when a benchmark is set, else the old metric with a warning. best.pt and Optuna follow it. Keep eval/* vs random teams as a logged sanity floor.
4. Refuse a benchmark whose engine version differs.
5. Tests in tests/test_tracking.py for the objective switch.
Update docs/monitoring.md, docs/tuning.md, docs/metrics.md and decision record 0002.
```

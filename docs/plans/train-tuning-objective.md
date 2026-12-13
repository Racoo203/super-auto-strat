## 22. Tuning objective — `train/tuning-objective`

Depends on: none.

```text
Make PPO tuning cheaper and its ranking less noisy. Today a trial's value is its single best game win rate against the benchmark, and two thirds of the eval games don't count towards it.
1. eval.objective (win_rate | battle_win_rate) picks the benchmark score a run is ranked by; eval.benchmark_only skips the other eval games. Defaults keep normal runs as they are.
2. A tuning trial's value is the mean of its last 3 evals. configs/tune/ppo-core.yaml uses battle_win_rate and benchmark_only.
3. tune.py refuses to continue a study whose trials were scored differently.
Document in docs/tuning.md and a new ADR.
```

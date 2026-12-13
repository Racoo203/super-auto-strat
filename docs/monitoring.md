# Monitoring training

[← Documentation home](../README.md#documentation)

Two dashboards run next to training on the server (`make up` starts them, and `make tune` /
`make validate` start them too). Both are bound to `127.0.0.1` on the server and reached through
the SSH tunnel: `ssh sas` (or `ssh -N sas`) from the laptop, see
[remote-access.md](remote-access.md). Then:

| Dashboard | URL (laptop) | Shows |
|---|---|---|
| TensorBoard | http://localhost:6006 | per-update curves of every run in `runs/` |
| Optuna dashboard | http://localhost:8080 | every run/trial in `runs/optuna.db`: params, value, state, user attrs |

Locally: `tensorboard --logdir runs` and `optuna-dashboard sqlite:///runs/optuna.db`.

On the server, `make logs` (or `make tune-logs` / `make validate-logs`) prints one line per update
and an `EVAL` line at each evaluation, `EVAL win 98% battles 81% ... | BENCH win 40% battles 55%`.

## Which metrics matter

Exact definitions of every key (unit, what it averages over, opponent, source line) are in
[metrics.md](metrics.md).

| Metric | Read it as |
|---|---|
| `eval/bench/win_rate` | **the objective** (with `eval.benchmark`). Games won against the benchmark on fixed seeds, the same for every run. Comparable over time and across runs on the same benchmark file. On `bench-v1`, the `greedy` bot scores 0.765 |
| `eval/bench/battle_win_rate/r1-4`, `r5-8`, `r9+` | battles won against the benchmark per round bucket: shows whether games are lost early (weak shopping) or late (weak scaling) |
| `eval/battle_win_rate` | battles won vs random teams on fixed seeds. A **sanity floor**: it should rise early and then saturate. It is the objective only for runs without a benchmark |
| `eval/ret` | mean episode return in the eval games. Still discriminates when win rates saturate |
| `eval/win_rate` | whole games won vs random teams. **Saturates** at 0.9–1.0 early (~update 175), so it can't rank runs. Kept as a sanity check |
| `eval/rounds`, `eval/wins`, `eval/losses` | how long games last, and how they're won or lost |
| `eval/invalid_rate` | share of masked-out actions attempted. Should stay ~0 |
| `eval/vs_ghosts/battle_win_rate` | vs the live self-play pool. Tends toward ~50% by design (it's playing itself), so a flat line is fine |
| `eval/h2h_p0_vs_p1/*` | with `n_policies` > 1: policy 0 vs policy 1's ghosts |
| `eval/vs_imported/battle_win_rate` | with `selfplay.ghosts_from`: vs the frozen imported ghosts only. Comparable across runs that import the same pool |
| `train/*` | self-play games: drift toward 50%, so they say little about strength |
| `loss/entropy` | falls slowly. A collapse to ~0 early means the policy stopped exploring (raise `entropy_coef`) |
| `loss/approx_kl`, `loss/clip_frac` | step size. Persistently high KL (≫ 0.02) or clip_frac (> 0.3) means updates are too big (lower `lr` / `n_epochs`). Always ~0 with `ppo.algo` `reinforce` / `a2c` ([metrics.md](metrics.md#loss-ppo-update-diagnostics)) |
| `loss/explained_var` | how well V(s) predicts returns. Should rise toward 1 |
| `diag/dormant_frac`, `diag/srank_frac` | network health. Dormant units growing and effective rank falling while the win rate stalls: the network is losing plasticity ([how to read them](metrics.md#reading-them-too-small-too-big-or-losing-plasticity)) |
| `diag/grad_norm` | gradient size before clipping. Spikes warn of divergence |
| `ghosts/pool_size`, `ghosts/random_frac` | self-play pool health |
| `perf/sps` | environment steps per second |

In the Optuna dashboard a tuning trial's **value** is its mean `eval/bench/battle_win_rate` over its last 3
evals ([ADR 0007](decisions/0007-tuning-objective.md)). Any other trial's **value** is its best
objective: `eval/bench/win_rate` with a benchmark, else `eval/battle_win_rate`. The user attr `objective` says which. Don't compare values of
trials with different objectives (see [tuning.md](tuning.md#the-objective)).
User attrs record `git_commit`, `run_name`, `best_update`, `objective`, `benchmark` and
`benchmark_name` (with a benchmark), `resumed_from_update`, `config_file` and `overrides` (from
`run.py`) and, for tuned launches, `params_from_trial`. Tuning trials also record `tuned_params`.

A run without a benchmark prints `warning: no benchmark set ...` at the start. Configs that list
`configs/base.yaml` under `defaults:` set `eval.benchmark: benchmarks/bench-v1.jsonl`; otherwise
add the override `eval.benchmark=benchmarks/bench-v1.jsonl` (in `.env`: `EXTRA_ARGS`) unless you
mean to use the old objective.

## Rules for the Optuna dashboard

- **Never delete a study or a trial while a run is writing to it.** That is what caused the
  `KeyError: 'Record does not exist.'` crash at update 99 of `server-selfplay-01`. Training now
  survives it with a warning, but the rest of that run is untracked in Optuna, and a run launched
  with `--from-trial` needs its source trial on every restart. Delete only when nothing is running
  (`make ps`), and `make backup` first.
- **Studies:** `ppo` = plain runs (every launch or restart of a run is a new trial), `ppo-tune` =
  tuning trials, `ppo-validate` = seeded reruns, `ppo-sweep` = sweep runs. See [tuning.md](tuning.md#studies).
- **Smoke runs and tests never appear here.** `make smoke` writes to `/tmp/smoke` inside a throwaway
  container, and the tests use temporary directories. Anything you see in the dashboard is real
  and lives in `runs/`.
- One long run with restarts shows up as several `ppo` trials with the same `run_name`. The later
  ones have `resumed_from_update` set.

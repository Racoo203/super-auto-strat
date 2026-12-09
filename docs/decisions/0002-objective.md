# 0002. The objective is the battle win rate vs random teams

Status: Accepted. To be replaced by a fixed benchmark in `eval/benchmark-objective`.

## Context

One number has to rank checkpoints (`best.pt`) and Optuna trials. Candidates:

- `train/*` from self-play games: drifts toward 50% because the agent plays its own ghosts
  ([0001](0001-ghost-self-play.md)).
- `eval/win_rate`, whole games won vs random teams: saturates at ~1.0 early on, so it can't rank
  runs (`agents/ppo/train.py:24`–`25`).
- `eval/battle_win_rate`, battles won vs random teams on fixed seeds: keeps improving after the
  agent wins almost every game (`agents/ppo/train.py:69`–`70`).

## Decision

`OBJECTIVE = "eval/battle_win_rate"` (`agents/ppo/train.py:71`). Every `eval_every` updates,
policy 0 plays `eval_episodes` games on fixed seeds against random teams. The pooled battle win
rate (`agents/ppo/evaluate.py:205`) is reported to Optuna as the trial value, and `best.pt`
follows it (`agents/ppo/train.py:283`). `eval/win_rate` is still logged as a sanity check.
Definitions are in [metrics.md](../metrics.md).

## Consequences

- Comparable across runs and over time, as long as the engine and `eval_episodes` stay the same.
- Random teams are a weak, fixed opponent, so the metric also saturates eventually and does not
  measure play against strong teams. `eval/vs_imported/*` partly fills that gap when runs import
  the same ghost pool.
- Battles are pooled across games, so long games weigh more, and draws count as non-wins.
- `eval/benchmark-objective` replaces this with a frozen benchmark of scripted-bot and
  checkpoint ghosts. This record will then be superseded.

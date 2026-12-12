# 0005. Discount once per round, not once per shop action

Status: Accepted (branch `env/round-discount`).

## Context

PPO discounted once per env step (`gamma` = 0.99), but one env step is one shop action, and the
reward only arrives when a round ends in a battle (`SapEnv._end_turn`, `sap/env/sap_env.py:136`).
A round takes anywhere from 1 to `max_shop_actions` steps. So each extra shop action shrank every
future reward by another factor of 0.99: the same team and the same battle were worth less after
a 20-action round than after a 3-action one.

When the policy expects to lose (a negative return), that discount pays it to stall: free actions
such as moves and freezes push the losses further away, until `max_shop_actions` (50) forces the
turn. The discount should measure distance in rounds, the unit the game is played in.

## Decision

- `SapEnv.step` reports `info["round_end"]` (and `info["round_shop_actions"]`) on every step that
  ran a battle, whether the agent ended the turn or `max_shop_actions` did.
- The rollout stores a per-step discount γ_t (`RolloutBuffer.gammas`): `ppo.gamma` on a step that
  ended a round, 1.0 on a shop action (`ppo.gamma_mode: round`, `step_gammas` in
  `agents/ppo/core/rollout.py:23`). `compute_gae` takes that (T, N) tensor; a scalar still works.
  λ stays per step, so credit inside a round still decays with `gae_lambda`.
- `gamma_mode: round` is the default, with `gamma` = 0.97 per round (about a 33-round horizon,
  close to a full game). `gamma_mode: step` keeps the old behaviour. A saved config with a `gamma`
  but no `gamma_mode` (every checkpoint and `config.yaml` written before this change) loads as
  `step` (`ExperimentConfig.from_dict`, `agents/ppo/config.py:267`).
- `env.max_shop_actions` drops from 50 to 30: no sensible round needs more.
- Training and every evaluation log `shop_actions_per_round` (mean, p90, max) and
  `forced_end_turn_rate`, so stalling shows up directly ([metrics.md](../metrics.md)).

## Consequences

- Returns, values and advantages are on a different scale than before, so `train/*` returns,
  `loss/value` and `loss/explained_var` of runs on either side of this change can't be compared.
  Win rates still can.
- Old checkpoints load and fine-tune with their own discount (`step`). Resuming an old run under
  the new defaults is refused as a config change unless `ppo.gamma_mode=step` (and the old
  `gamma`) are set, or `--force` is given.
- The observation's "shop actions used" feature is `shop_actions / max_shop_actions`, so lowering
  the cap rescales it: a network trained with 50 sees larger values for the same count. The
  observation size is unchanged and `ENGINE_VERSION` is not bumped, since the engine's rules didn't
  change.
- Within a round there is no discount, so nothing pushes the policy to end a round early either;
  `max_shop_actions` and the round metrics are the guard against long rounds.

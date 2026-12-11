## 13. Per-round discounting and action-cap metrics — `env/round-discount`

Depends on: nothing. Do this before any new long run.

```text
In this repo, PPO discounts per env step (gamma=0.99 in agents/ppo/config.py PPOParams; agents/ppo/core/advantages.py compute_gae), but reward only arrives at end_turn (sap/env/sap_env.py _end_turn). So each extra shop action shrinks every future reward by 0.99, and when the expected return is negative the policy gains by burning free actions (move/freeze) until max_shop_actions forces the turn. Discount per round instead.
1. SapEnv.step: add info["round_end"] = True on any step that ran _end_turn (voluntary or forced).
2. Rollout buffer (agents/ppo/core/buffer.py, rollout.py): store a per-step discount gamma_t = gamma if the step ended a round else 1.0 (gamma_mode="round"), or gamma everywhere (gamma_mode="step", today's behaviour). compute_gae takes a (T, N) gamma tensor; keep the scalar call working. lambda stays per step.
3. PPOParams.gamma_mode: "round" | "step", default "round"; gamma default 0.97 per round in round mode. Record it in the checkpoint config; old checkpoints load as "step".
4. Log train/shop_actions_per_round (mean, p90, max) and train/forced_end_turn_rate per update, and the same under eval/.
5. EnvConfig.max_shop_actions default 30 (was 50). Keep it configurable.
6. Tests: compute_gae with a per-step gamma tensor equals the scalar version when all entries are equal, and matches a hand-computed case where gamma only applies at round ends.
Update docs/architecture.md (episode section), docs/metrics.md and add docs/decisions/0005-round-discount.md.
```

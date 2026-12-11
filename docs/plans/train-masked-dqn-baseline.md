## 19. Masked DQN baseline (optional) — `train/masked-dqn-baseline`

Depends on: 13.

```text
Add an off-policy value-based baseline: n-step double DQN with dueling heads and illegal-action masking (target max taken over legal next actions only), per-round discount as in PR 13, prioritised replay optional. agents/dqn/ with its own train loop but the same env, ghost opponents, evaluation and benchmark objective as PPO, so league ratings are comparable. Config configs/experiments/dqn.yaml. Tests for the masked target and n-step return. This is the deep form of n-step SARSA/Q-learning; run it only if PR 15 shows the on-policy family stalling.
```

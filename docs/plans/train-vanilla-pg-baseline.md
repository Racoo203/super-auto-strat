## 15. Vanilla policy-gradient baseline — `train/vanilla-pg-baseline`

Depends on: 13.

```text
Add REINFORCE-with-baseline (and A2C) as configurations of the existing trainer, so PPO's extra machinery has to justify itself.
1. PPOParams.algo: "ppo" (default) | "reinforce" | "a2c". reinforce: gae_lambda=1 (Monte-Carlo returns), n_epochs=1, one minibatch = whole batch, no ratio clipping (loss = -logp * A), value head still trained as the baseline. a2c: same but with the configured gae_lambda.
2. Implement in agents/ppo/core/losses.py as a branch of the loss, not a new trainer. Log the algo into checkpoints and Optuna attrs.
3. configs/experiments/reinforce.yaml and a2c.yaml, matched to the PPO baseline's env steps and seeds.
4. Test: with algo=reinforce, one update's policy loss equals -mean(logp * normalised MC advantage) on a tiny fixed rollout.
Report the comparison as benchmark win rate and league rating vs env steps, 3 seeds each, in docs/training.md.
```

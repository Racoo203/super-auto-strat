## 18. Behaviour-cloning warm start — `train/bc-pretrain`

Depends on: 14.

```text
Let agents/ppo/analysis/distill.py use a scripted bot as the teacher, so PPO can start from a policy that already plays sensibly.
1. --teacher bot:greedy | bot:search (agents/baselines): the target is the bot's action (cross-entropy on the masked logits), value target = Monte-Carlo return of the teacher's games. Keep DAgger (beta decay) so the student sees its own states, the bot labels them.
2. Then fine-tune with PPO via run.init_from (already supported). Add a KL-to-teacher penalty option for the first N updates (ppo.bc_kl_coef, decays to 0) so PPO doesn't wash the warm start out at once.
3. Tests: bot-teacher labels are legal under the mask; a tiny student reaches >95% agreement with greedy on a fixed state set.
Compare to PPO from scratch: env steps to reach the greedy bot's benchmark win rate, 3 seeds. Document in docs/training.md.
```

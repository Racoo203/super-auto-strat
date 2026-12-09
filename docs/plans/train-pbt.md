## 12. Population-based training — `train/pbt`

Depends on: 8, 9, 11.

```text
Add population-based training (Jaderberg et al. 2017) on top of the existing multi-policy training (PolicySet, per-policy optimisers, n_policies, opponents='others').
1. A PBTConfig: population size (default 4), interval (default 50 updates), truncation fraction (0.25), perturb factors (0.8, 1.2), the genes to evolve (lr, entropy_coef, clip_eps, gae_lambda, ghost_history_prob), and bounds.
2. Per-policy hyperparameters: each member has its own PPOParams (lr via its optimizer's param groups).
3. Every interval: compute fitness = benchmark game win rate (eval/bench) plus TrueSkill mu - 3 sigma from in-population head-to-heads (agents/ppo ratings). The bottom quarter copies weights and optimizer state from a random top-quarter member, then perturbs each gene. Log the event and each member's genes and lineage to runs/<name>/pbt.jsonl and TensorBoard (pbt/p{i}/*).
4. Optional exploiter slot whose fitness is win rate against the current leader only.
5. Checkpoints and resume must restore every member's genes and lineage.
6. Config via configs/pbt/pbt-4.yaml. Tests for the exploit/explore step on tiny models, and resume.
Document in docs/training.md and add decision record 0004-pbt.
```

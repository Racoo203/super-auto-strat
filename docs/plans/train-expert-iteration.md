## 20. Expert iteration (later) — `train/expert-iteration`

Depends on: 14, 18.

```text
AlphaZero-style loop without a full game tree: the one-turn search bot (PR 14) uses the current policy as its action prior and the value head to score leaves alongside battle rollouts; the policy is trained to imitate the search's chosen actions (cross-entropy) and the value head on game outcomes; repeat. Reuse distill.py's training loop with the search as teacher. Log search-vs-raw-policy win rate each iteration; stop when it closes. Start only once PR 14's bot clearly beats PPO in the league.
```

Sources: Wolpertinger https://arxiv.org/abs/1512.07679 · DGRL https://arxiv.org/html/2602.08616v1 · MAN https://arxiv.org/abs/2209.09329 · Huge-action-space reduction https://arxiv.org/pdf/2012.10200 · SimBa https://arxiv.org/abs/2410.09754 · super-ml-pets https://github.com/andreped/super-ml-pets

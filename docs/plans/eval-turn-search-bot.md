## 14. One-turn search bot — `eval/turn-search-bot`

Depends on: nothing (uses agents/baselines from PR 6).

```text
Add a search-based scripted player to agents/baselines/: 'search'. At each shop phase it plans the whole turn, then plays the plan.
1. Copy the Game (deep copy or sap/serialize), and run a beam search (width B, default 16, depth up to 12 actions) over legal shop actions from sap/env/masking.py, never expanding reroll (stochastic) except as a final 'reroll then greedy' leaf. Deduplicate end states by team contents.
2. Score each candidate end team by simulating battles against K ghosts (default 32) drawn from a GhostPool (--ghosts path, e.g. benchmarks/bench-v1.jsonl filtered to the current round +-1), using sap.battle; score = mean outcome. Fixed seeds so results are reproducible.
3. Bot.act plays the best plan's next action; replan at the start of each round and after a reroll.
4. CLI: python -m agents.baselines.play --bot search --beam 16 --ghosts benchmarks/bench-v1.jsonl, and add it to the league (agents/ppo/league.py) as bot:search.
5. Report actions/sec; keep a --budget-ms per turn.
6. Tests: only legal actions over 10 seeded games; with K ghosts all equal to one fixed team, it picks a team that beats it when one exists in a tiny hand-built shop.
Document in docs/training.md and docs/metrics.md. This is the strongest non-learning reference and the teacher for PRs 18 and 20.
```

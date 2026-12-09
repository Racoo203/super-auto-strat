## 11. Prioritised opponent sampling — `selfplay/pfsp`

Depends on: 10.

```text
Add prioritised fictitious self-play (PFSP) to the ghost pool.
1. Track, per (policy, ghost source, round bucket), a running win rate of the policy against ghosts from that source (exponential moving average), updated from battle records in the rollout.
2. GhostPool.sample: with sampling='pfsp', weight candidate sources by (1 - win_rate)^p (p configurable, default 2), so a policy meets opponents it struggles against more often. sampling='uniform' keeps today's behaviour and stays the default.
3. Config keys in SelfPlayConfig: sampling, pfsp_power. Log ghosts/pfsp_entropy (how spread out the sampling is).
4. Tests: with fixed win rates, the sample frequencies match the weights; uniform mode is unchanged.
Update docs/architecture.md (self-play section) and docs/metrics.md.
```

# 0001. Self-play through asynchronous ghost opponents

Status: Accepted

## Context

Super Auto Pets is asynchronous: a player never waits for anyone. At round *r* they fight a
*ghost*, a frozen copy of a team some other player had at round *r* (`sap/ghosts.py:1`–`5`).
Training only against random teams (`opponent="random"`) quickly saturates: the agent wins almost
every game and the signal stops ranking policies (`agents/ppo/train.py:101`–`102`). We wanted
self-play that

- keeps each environment an ordinary single-agent `SapEnv`, so vectorised PPO works as is;
- lets any number of policies train at once without lockstep matchmaking;
- keeps older strategies around, so the policy does not forget how to beat them.

## Decision

Opponents are ghosts drawn from a `GhostPool` keyed by round (`sap/ghosts.py:130`). Each round
holds three groups (`sap/ghosts.py:11`–`14`):

- `recent`: a FIFO of the newest teams;
- `history`: a uniform reservoir of everything pushed out of `recent`, a cheap league of past
  policies;
- `frozen`: teams imported from another run (`selfplay.ghosts_from`), never evicted.

Once per update, after the rollout, every team that fought is harvested into the pool, tagged
with the policy that built it. Then every seat gets a new `GhostOpponent` over the updated pool
(`agents/ppo/selfplay/pool.py:1`–`10`, `agents/ppo/train.py:405`–`408`). Opponents are therefore
at most one update old. When no ghost exists for a round, or with probability
`random_opponent_prob`, a seat fights a random team (`sap/ghosts.py:321`). With `n_policies > 1`
and `opponents="others"`, a policy only meets other policies' ghosts and the imports
(`agents/ppo/selfplay/pool.py:50`). The pool is pure data and pickles, so vector-env workers get a copy
(`sap/ghosts.py:25`). It is saved to `ghosts/*.jsonl` and restored on resume.

## Consequences

- No seat ever waits on another. Self-play costs two vector-env calls per update.
- A policy's own `train/*` and `eval/vs_ghosts/*` win rates drift toward ~50% by design, so they say
  little about strength. Strength is measured against fixed opponents instead ([0002](0002-objective.md)).
- Ghost pools are tied to the rule set that produced them. Mixing pools across engine changes is
  silent today. `engine/version-stamp` adds a guard.
- Sampling inside the pool is uniform within a group by default. `selfplay.sampling: pfsp` adds
  opponent prioritisation by source (`selfplay/pfsp`; [architecture.md](../architecture.md#self-play-with-ghosts)).

## 8. Ratings league — `eval/ratings-league`

Depends on: 7.

```text
Add skill ratings for policies and bots in this repo.
1. agents/ppo/ratings.py: Bradley-Terry maximum-likelihood fit over a list of match results (player_a, player_b, outcome in {1, 0.5, 0}), on the Elo scale (400 log10), with anchor players held at fixed ratings (default: scripted 'greedy' bot = 1000) and bootstrap confidence intervals over games. Also an online TrueSkill rating (use the trueskill package or implement it) exposing mu and sigma.
2. A match = one game of player A against B's ghosts (agents/ppo/evaluate.head_to_head), on fixed seeds, played in both directions. Record game outcome and each battle result.
3. CLI python -m agents.ppo.league add <checkpoint|bot:name> ... and python -m agents.ppo.league play --games 50: Swiss-style scheduling (each new player meets the anchors plus about 6 players near its current rating), appending to runs/league/matches.jsonl (append-only, with engine version) and writing runs/league/ratings.csv and a win-rate matrix CSV.
4. Refuse to mix engine versions in one league.
5. Unit tests for the fit on synthetic data with known strengths, and for anchoring.
Document in docs/metrics.md: ratings are relative, anchored to the greedy bot, valid within one engine version, and must be read with the win-rate matrix because of non-transitivity.
```

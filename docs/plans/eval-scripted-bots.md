## 6. Scripted baseline bots — `eval/scripted-bots`

Depends on: 4.

```text
Add scripted (non-learning) players to this repo so we have fixed reference opponents.
1. agents/baselines/ with a common interface: act(env: SapEnv, obs, mask) -> action index, usable wherever agents/ppo/evaluate.play_episode uses a model. Refactor play_episode to accept either a model or a baseline (a small Policy protocol), without changing its outputs for models.
2. Bots: 'greedy' (buy affordable pets, stack onto duplicates, sell the weakest when full, spend leftover gold on food for the front pet, then end turn); 'stacker' (prioritises levelling one or two pets); 'buy_one' (buys one pet per turn, a weak floor). Use only legal actions from the mask.
3. CLI: python -m agents.baselines.play --bot greedy --games 300 --seed 0 prints battle win rate and game win rate vs random teams, and --save-ghosts path.jsonl writes every team the bot fought with as a GhostPool file (sap/ghosts.py format, with the engine version).
4. Tests: each bot only takes legal actions over 20 seeded games and finishes every game.
Document the bots in docs/training.md and docs/metrics.md (expected rough win rates as a sanity check).
```

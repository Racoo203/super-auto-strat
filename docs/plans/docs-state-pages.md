## 1. Document project state — `docs/state-pages`

Depends on: nothing.

```text
Add four documentation pages to this repo (super-auto-strat: a Super Auto Pets-style engine in sap/, a Gymnasium env in sap/env/, PPO self-play in agents/ppo/). No code changes.
1. docs/metrics.md: for every metric logged by agents/ppo/train.py, tracking.py and evaluate.py (train/*, loss/*, ghosts/*, perf/sps, eval/*, eval/vs_ghosts/*, eval/vs_imported/*, eval/h2h_p0_vs_p1/*), give its exact definition, unit, what it is averaged over, the opponent, and the file:line where it is computed. Read the code; don't guess. Note that train/* only counts games that ended inside the update and that eval/battle_win_rate pools battles across games with draws in the denominator.
2. docs/fidelity.md: the target ('Turtle Pack, wiki as of <date>'), known deviations from the real game (Sloth spawns uniformly instead of 1/10,000; Lime and Pancakes are Puppy Pack foods but in our pool; Bread is missing; pets.csv predates current values, e.g. Peacock and Rabbit; no life regained at turn 3; the level-up bonus adds one random pet instead of offering a choice of two; level-3 values assumed to be 3x level 1). Mark each Open.
3. docs/roadmap.md: Now / Next / Later, listing the branches: engine version stamp, parity reference, Turtle fidelity fixes, scripted bots, benchmark objective, ratings league, OmegaConf configs, package layout, PFSP, PBT.
4. docs/decisions/0001-ghost-self-play.md, 0002-objective.md, 0003-flat-mlp.md: short ADRs (context, decision, consequences) reconstructed from docstrings in train.py, sap/ghosts.py and network.py.
Link all four from README.md's documentation tables. Check every file:line reference you write.
```

# Super Auto Strat: PR plan

Source: the audit "Super Auto Strat: pipeline audit and next steps" (2026-12-09, repo at commit `f347456`).
Doc: https://claude.ai/artifact/XAYQ7fh9ULsCEz4weKYv5S

Twelve PRs, one branch each, in dependency order. Branch each one from an up-to-date `main`.
PR 1 can start now. PRs 2–4 fix the engine and must merge before any new training run.
PRs 9 and 10 can run alongside 6–8 if you want two streams.

| # | Branch | Depends on | Breaks old checkpoints / ghosts? |
|---|---|---|---|
| 1 | `docs/state-pages` | none | No |
| 2 | `engine/version-stamp` | none | No. Adds a version field; old files still load |
| 3 | `engine/parity-reference` | 2 | No |
| 4 | `engine/turtle-fidelity` | 3 | **Yes**: new engine version, observation size changes |
| 5 | `engine/level-up-choice` (optional) | 4 | **Yes**: observation size changes (action space kept) |
| 6 | `eval/scripted-bots` | 4 | No |
| 7 | `eval/benchmark-objective` | 6 | New objective |
| 8 | `eval/ratings-league` | 7 | No |
| 9 | `config/omegaconf-yaml` | 7 | Config file format |
| 10 | `refactor/package-layout` | 9, and nothing else open | Import paths only |
| 11 | `selfplay/pfsp` | 10 | No |
| 12 | `train/pbt` | 8, 9, 11 | New training mode |

## Checklist

- [x] 1. `docs/state-pages`
- [x] 2. `engine/version-stamp`
- [x] 3. `engine/parity-reference`
- [x] 4. `engine/turtle-fidelity`
- [x] 5. `engine/level-up-choice` (optional)
- [x] 6. `eval/scripted-bots`
- [x] 7. `eval/benchmark-objective`
- [x] 8. `eval/ratings-league`
- [x] 9. `config/omegaconf-yaml`
- [ ] 10. `refactor/package-layout`
- [ ] 11. `selfplay/pfsp`
- [ ] 12. `train/pbt`

## Definition of done (every PR)

- `uv run python -m pytest -q` passes.
- The CPU smoke run in `.github/workflows/ci.yml` still works.
- The docs named in the prompt are updated.
- Small commits, on that PR's branch only.

---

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

## 2. Engine version stamp — `engine/version-stamp`

Depends on: nothing.

```text
In this repo (sap/ = game engine, agents/ppo/ = PPO), checkpoints and ghost pools from different rule sets can currently be mixed silently. Add an engine version:
1. sap/version.py with ENGINE_VERSION (start at 1) and engine_fingerprint(): a short hash of sap/data/pets.csv, the ITEM_POOL and PERKS definitions, and the constants in sap/config.py.
2. Write both into GhostPool.save headers (sap/ghosts.py), into save_checkpoint (agents/ppo/checkpoints.py) and as Optuna user attrs in agents/ppo/experiments.py.
3. GhostPool.load / import_frozen and load_weights / --init-from / --resume: if the stored fingerprint differs from the current one, raise a clear error unless allow_engine_mismatch=True (add a --allow-engine-mismatch flag to run.py). Files without a version load with a warning.
4. Tests in tests/test_ghosts.py and tests/test_ppo.py for match, mismatch and missing.
Document the rule in docs/architecture.md and docs/fidelity.md: any change to pets.csv, items, perks or sap/config.py needs an ENGINE_VERSION bump.
```

## 3. Parity reference and tests — `engine/parity-reference`

Depends on: 2.

```text
Create a pinned reference for Turtle Pack pets and a parity test suite in this repo (Super Auto Pets-style engine in sap/).
1. Build sap/data/reference/turtle_<YYYY-MM>.csv with columns pet, tier, attack, health, level, trigger, numbers (the ability's numeric values per level, e.g. attack_gain=3;health_gain=0), uses_limit, limit_scope (turn/battle), source_url. Fill it from https://superautopets.wiki.gg pages for all 60 Turtle Pack pets plus the Turtle Pack food list (Turtle_Pack page: T1 Honey, Apple; T2 Cupcake, Meat Bone, Sleeping Pill; T3 Cake, Salad Bowl, Garlic; T4 Pear, Canned Food, Bread; T5 Sushi, Chocolate, Chili; T6 Pizza, Mushroom, Melon, Steak). Record anything ambiguous in a notes column.
2. tests/parity/test_pet_parity.py: parametrised over the reference, construct small scenarios with sap.events.Context and check each ability's numbers at levels 1-3 and base stats against sap/data/pets.csv. Mark known mismatches with pytest.mark.xfail(strict=True, reason=...), not skip, so fixing one forces removing its marker.
3. tests/parity/test_food_parity.py: the shop food pool per tier equals the reference.
Don't change engine behaviour in this branch. Update docs/fidelity.md with the list of xfails.
```

## 4. Turtle Pack fidelity fixes — `engine/turtle-fidelity`

Depends on: 3.

```text
Fix the engine deviations listed in docs/fidelity.md and turn the xfail parity tests in tests/parity/ into passing tests. Bump ENGINE_VERSION in sap/version.py.
1. Sloth: remove it from uniform shop sampling (sap/pets.py random_pet, pets_up_to_tier). Add a 1/10,000 chance per roll that the leftmost unfrozen pet slot is a Sloth (sap/store.py _roll). Replace Sloth as a filler pet in tests (tests/test_shop_features.py) with a real tier-1 pet or a test helper.
2. Foods (sap/items.py): remove Lime and Pancakes from the Turtle Pack (keep them defined with packs=('Puppy Pack',) if other code needs them). Add Bread (tier 4). Check its perk, value and cost on https://superautopets.wiki.gg/wiki/Bread and implement it in sap/perks.py and sap/abilities.py.
3. Lives (sap/game.py): at the start of round 3, if lives < STARTING_LIVES, gain one life.
4. Fix every pet whose numbers differ from the reference (at least Peacock +3 attack per level, Rabbit 3 uses per turn), in sap/abilities.py and sap/data/pets.csv.
The observation and action sizes may change (sap/env/observation.py), so old checkpoints won't load; that is expected. Update docs/game-rules.md and docs/fidelity.md. Run the full suite and the smoke train.
```

## 5. Level-up choice (optional) — `engine/level-up-choice`

Depends on: 4.

```text
In the real game, a level-up offers a choice between two pets from the next tier. Our engine appends one random pet (sap/store.py add_level_up_pet). Implement the choice:
1. After a level-up in the shop, the Store holds a pending offer of two next-tier pets. The game must resolve it before any other shop action except sell (check how the real game behaves on the wiki).
2. Add two actions to sap/env/actions.py ('pick_levelup', 0/1) and the matching masks in sap/env/masking.py. While an offer is pending, only those two (plus sell, if allowed) are legal. Add the offer to the observation (sap/env/observation.py).
3. Update the terminal UI (sap/cli.py) and the renderer (sap/env/render.py).
4. Tests for masking, observation size and the CLI path. Bump ENGINE_VERSION.
This changes the action space, so all checkpoints become incompatible; note it in docs/fidelity.md.
```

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

## 7. Benchmark objective — `eval/benchmark-objective`

Depends on: 6.

```text
Replace the evaluation objective (currently eval/battle_win_rate vs random teams, OBJECTIVE in agents/ppo/train.py) with a fixed benchmark.
1. scripts or a CLI agents/ppo/benchmark.py build --out benchmarks/bench-v1.jsonl: combines ghosts from the scripted bots (agents/baselines, about 500 games each) and, optionally, from given checkpoints via evaluate.ghosts_from. Records the engine version and its contents in a header and in benchmarks/README.md. Benchmarks are never edited in place; new tiers get new files.
2. PPOConfig: benchmark: str = '' and eval_episodes default 200. When set, train.py evaluates policy 0 against it with GhostOpponent(pool, frozen_prob=1.0) on fixed seeds, logging eval/bench/* (same keys as summarize_records) plus battle win rate by round bucket (1-4, 5-8, 9+).
3. OBJECTIVE becomes eval/bench/win_rate (games won) when a benchmark is set, else the old metric with a warning. best.pt and Optuna follow it. Keep eval/* vs random teams as a logged sanity floor.
4. Refuse a benchmark whose engine version differs.
5. Tests in tests/test_tracking.py for the objective switch.
Update docs/monitoring.md, docs/tuning.md, docs/metrics.md and decision record 0002.
```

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

## 9. YAML experiment configs — `config/omegaconf-yaml`

Depends on: 7.

```text
Move this repo's experiment configuration to YAML with OmegaConf (not Hydra).
1. Split agents/ppo/config.py PPOConfig into dataclasses RunConfig, PPOParams, SelfPlayConfig, EvalConfig, EnvConfig (EnvConfig = SapEnv kwargs: rewards, invalid_action_penalty, max_shop_actions, max_rounds) inside an ExperimentConfig. Add ExperimentConfig.from_flat() so old checkpoints' flat cfg dicts still load.
2. run.py: --config path.yaml plus key=value overrides. Precedence: dataclass defaults < files in the YAML's defaults: list < the experiment file < --from-trial < CLI overrides. Keep --name, --resume, --from-trial, --allow-engine-mismatch. Drop the other per-field flags after mapping each one in docs/training.md.
3. Pass EnvConfig through to make_vec_env and evaluate (train() already takes env_kwargs).
4. Save the resolved config to runs/<name>/config.yaml. On --resume, diff against it and refuse on mismatch unless --force.
5. configs/base.yaml, configs/experiments/baseline-selfplay.yaml, configs/tune/ppo-core.yaml (move the search space from tune.py:suggest_config into YAML). tune.py and validate.py take --config too.
6. Update compose.yaml, Makefile and .env.example so the server uses CONFIG=configs/experiments/<x>.yaml.
Tests for precedence, resume mismatch and loading an old flat checkpoint.
```

## 10. Package layout — `refactor/package-layout`

Depends on: 9. Merge only when no other branch is open.

```text
Pure move, no behaviour change. Merge this when no other branch is open.
Reorganise agents/ppo/ into: core/ (network, buffer, advantages, losses, rollout, policies), selfplay/ (selfplay glue, league/PFSP code), evaluation/ (evaluate, validate, benchmark, ratings, league), analysis/ (analysis, report, datasets, distill), cli/ (run, tune, watch, replay and other entry points). Keep train.py and config.py at agents/ppo/.
Keep every documented command working: python -m agents.ppo.run, .tune, .validate, .watch, .replay, .report, .distill, .datasets must still run, via thin modules or re-exports. Keep agents/ppo/__init__.py exports.
Move PPO.ipynb to notebooks/. Mirror tests into tests/engine, tests/env, tests/agent, tests/parity.
Use git mv so history follows. Update every path in README.md, docs/ and the Makefile. Run the full test suite and every CLI's --help.
```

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

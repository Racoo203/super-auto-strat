# Super Auto Strat: PR plan

Source: the audit "Super Auto Strat: pipeline audit and next steps" (2026-12-09, repo at commit `f347456`).
Doc: https://claude.ai/artifact/XAYQ7fh9ULsCEz4weKYv5S

PRs 1–12 come from the audit; PRs 13–20 come from the architecture and baselines research (2026-12-11, see the section at the end). One branch each, in dependency order. Branch each one from an up-to-date `main`.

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
| 13 | `env/round-discount` | none | No, but returns change: don't compare runs across it |
| 14 | `eval/turn-search-bot` | none | No |
| 15 | `train/vanilla-pg-baseline` | 13 | No |
| 16 | `analysis/capacity-diagnostics` | 13 | No |
| 17 | `arch/entity-encoder` | 16 | New arch only; `mlp` checkpoints still load |
| 18 | `train/bc-pretrain` | 14 | No |
| 19 | `train/masked-dqn-baseline` (optional) | 13 | New training mode |
| 20 | `train/expert-iteration` (later) | 14, 18 | New training mode |
| 21 | `docs/system-explorer` | none (rebase after 13 or 11 merge; its drift check will flag what changed) | No |
| 22 | `train/tuning-objective` | none | No, but tuning values change: start a new study |

## Checklist

Status checked 2026-12-11 against local `main` at `cde349b` (merge commits #1 to #11).

- [x] 1. `docs/state-pages` (merged, #1)
- [x] 2. `engine/version-stamp` (merged, #2)
- [x] 3. `engine/parity-reference` (merged, #3)
- [x] 4. `engine/turtle-fidelity` (merged, #4)
- [x] 5. `engine/level-up-choice` (merged, #5)
- [x] 6. `eval/scripted-bots` (merged, #6)
- [x] 7. `eval/benchmark-objective` (merged, #7)
- [x] 8. `eval/ratings-league` (merged, #8)
- [x] 9. `config/omegaconf-yaml` (merged, #9)
- [x] 10. `refactor/package-layout` (merged, #10)
- [x] 11. `selfplay/pfsp` (merged, #11)
- [x] 12. `train/pbt` (pending)
- [x] 13. `env/round-discount` (pending, do this before any new long training run)
- [x] 14. `eval/turn-search-bot` (pending; the 100-game benchmark scores still have to be run)
- [x] 15. `train/vanilla-pg-baseline` (pending; the 3-seed comparison still has to be run)
- [x] 16. `analysis/capacity-diagnostics` (pending; the sweep still has to be run)
- [x] 17. `arch/entity-encoder` (pending; the 3-seed comparison still has to be run)
- [x] 18. `train/bc-pretrain` (pending; the 3-seed comparison still has to be run)
- [x] 19. `train/masked-dqn-baseline` (optional, pending; run the 3-seed comparison only if PR 15's shows the on-policy family stalling)
- [x] 20. `train/expert-iteration` (later, pending; run it only once PR 14's bot clearly beats PPO in the league, which still has to be checked)
- [ ] 21. `docs/system-explorer` (pending, can start now)
- [x] 22. `train/tuning-objective` (pending; the study still has to be run on the server)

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

---

# Research round 2 (2026-12-11): architectures, algorithms, baselines

Context checked in code at `6c3ca1b`: `Discrete(132)` actions with masking (`sap/env/actions.py`), a 1,176-float observation (`sap/env/observation.py`), an MLP of (2048, 1024, 512) = about 5.1M parameters (`agents/ppo/config.py:45`), `gamma=0.99` applied **per shop action** (`agents/ppo/core/advantages.py`), reward only at `end_turn` (`sap/env/sap_env.py`), `max_shop_actions=50`.

Measured on 200 seeded games per policy (engine at `6c3ca1b`, random-team opponents): shop actions per round, greedy bot mean 4.0 / p99 8 / max 10; stacker mean 4.6 / max 7; uniformly random legal actions mean 10.3 / p90 22 / p99 38 / max 49, cap hit in 0.17% of rounds.

What was considered and **not** added as a PR:
- Wolpertinger (Dulac-Arnold 2015), DGRL (2026, up to 10^20 actions), MAN (2022, factorised sub-actions), binarisation / H-value reductions: all built for action spaces of 10^4 or more, or for spaces with a metric or independent factors. Ours is 132 masked actions; a softmax over 132 is cheap and exact. The combinatorial part (a whole turn's plan) is already broken into sequential atomic actions, which is what these papers' sequential-decomposition variants do. Revisit only if PR 5-style changes push the action count past a few thousand.
- LSTM / recurrent policy: the agent's information state is fully in the observation (team, shop, gold, round, lives, wins, actions used; the mask carries the undo rule). Opponents are sampled independently each round and are never seen before the battle, so memory has nothing to remember. Revisit only if the observation drops something (e.g. last opponent) on purpose.
- Tabular n-step SARSA: state space far too large. Its function-approximation form is DQN, which is PR 19.
- Off-the-shelf pretrained SAP agents (e.g. andreped/super-ml-pets, sapai-based): different engine, observation and action layout, so weights don't transfer. Our "pretraining" is behaviour cloning from our own bots (PR 18).
- Jev (TypeSafe AI, limited early access since 2026-09): a proprietary, closed-weights classifier API that answers multiple-choice questions about a given state with calibrated probabilities (70–500 ms a call). It isn't a game agent and can't be fine-tuned or trained by RL, and it has no Super Auto Pets knowledge. As a zero-shot policy it would cost one API call per shop action (about 75 a game, so 1–2 h and paid usage per 200-game evaluation) for a player that will likely sit near the greedy bot at best. Not worth a PR. If a zero-shot 'general model' reference is ever wanted, an LLM baseline in the league is the more informative version. Source: https://en.wikipedia.org/wiki/Jev_(AI_model)
- Full MCTS / AlphaZero over whole games: the shop is stochastic and the opponent hidden, so it would need determinised or stochastic-MuZero search. Too heavy for now; PR 14 (one-turn search) gets most of the value, and PR 20 builds on it.

## 13. Per-round discounting and action-cap metrics — `env/round-discount`

Depends on: nothing. Do this before any new long run.

```text
In this repo, PPO discounts per env step (gamma=0.99 in agents/ppo/config.py PPOParams; agents/ppo/core/advantages.py compute_gae), but reward only arrives at end_turn (sap/env/sap_env.py _end_turn). So each extra shop action shrinks every future reward by 0.99, and when the expected return is negative the policy gains by burning free actions (move/freeze) until max_shop_actions forces the turn. Discount per round instead.
1. SapEnv.step: add info["round_end"] = True on any step that ran _end_turn (voluntary or forced).
2. Rollout buffer (agents/ppo/core/buffer.py, rollout.py): store a per-step discount gamma_t = gamma if the step ended a round else 1.0 (gamma_mode="round"), or gamma everywhere (gamma_mode="step", today's behaviour). compute_gae takes a (T, N) gamma tensor; keep the scalar call working. lambda stays per step.
3. PPOParams.gamma_mode: "round" | "step", default "round"; gamma default 0.97 per round in round mode. Record it in the checkpoint config; old checkpoints load as "step".
4. Log train/shop_actions_per_round (mean, p90, max) and train/forced_end_turn_rate per update, and the same under eval/.
5. EnvConfig.max_shop_actions default 30 (was 50). Keep it configurable.
6. Tests: compute_gae with a per-step gamma tensor equals the scalar version when all entries are equal, and matches a hand-computed case where gamma only applies at round ends.
Update docs/architecture.md (episode section), docs/metrics.md and add docs/decisions/0005-round-discount.md.
```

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

## 15. Vanilla policy-gradient baseline — `train/vanilla-pg-baseline`

Depends on: 13.

```text
Add REINFORCE-with-baseline (and A2C) as configurations of the existing trainer, so PPO's extra machinery has to justify itself.
1. PPOParams.algo: "ppo" (default) | "reinforce" | "a2c". reinforce: gae_lambda=1 (Monte-Carlo returns), n_epochs=1, one minibatch = whole batch, no ratio clipping (loss = -logp * A), value head still trained as the baseline. a2c: same but with the configured gae_lambda.
2. Implement in agents/ppo/core/losses.py as a branch of the loss, not a new trainer. Log the algo into checkpoints and Optuna attrs.
3. configs/experiments/reinforce.yaml and a2c.yaml, matched to the PPO baseline's env steps and seeds.
4. Test: with algo=reinforce, one update's policy loss equals -mean(logp * normalised MC advantage) on a tiny fixed rollout.
Report the comparison as benchmark win rate and league rating vs env steps, 3 seeds each, in docs/training.md.
```

## 16. Network-capacity diagnostics and size sweep — `analysis/capacity-diagnostics`

Depends on: 13.

```text
Add the measurements that tell whether the policy network is too small or too big, then a sweep.
1. Log every eval in agents/ppo/train.py: value explained variance (1 - Var(returns - V)/Var(returns)), dormant-neuron fraction per layer (Sokar et al. 2023: share of units whose mean |activation| / layer mean < 0.025 on the latest batch), effective rank of the last hidden layer (srank, delta=0.01), policy entropy, approx KL and clip fraction (if not already), grad norm before clipping, and param count. Keys: diag/*.
2. RunConfig.arch "simba": residual MLP blocks with LayerNorm and running observation normalisation (SimBa, Lee et al. 2024/ICLR 2025), sizes from run.hidden. Optional separate value network: run.shared_trunk: bool (default true).
3. configs/sweeps/capacity.yaml: mlp (256,256), (512,512), (1024,512), (2048,1024,512) and simba width 256/512 x 2/4 blocks; same env steps, 3 seeds. A script scripts/capacity_report.py that plots benchmark win rate vs params and vs wall-clock, and the diag/* curves.
4. Tests for the diagnostics on a toy network with known dead units.
Document in docs/metrics.md how to read them: too small = explained variance and benchmark win rate both plateau low and rise with width; too big / losing plasticity = dormant fraction and falling srank grow over training while win rate stalls, and smaller or SimBa nets match it at less cost.
```

## 17. Entity encoder — `arch/entity-encoder`

Depends on: 16.

```text
Add RunConfig.arch "entity": treat the observation as a set of entities instead of one flat vector.
1. Split the observation with sap/env/observation.py observation_layout() into globals, 5 team pet blocks, 7 shop pet blocks, 6 item blocks. Embed each block with a shared per-type MLP (team and shop pets share one, with a learned slot-position and team/shop type embedding), then 2 transformer encoder layers (d=128, 4 heads) over the 18 entities plus a globals token.
2. Action logits built from entity embeddings (pointer-style): buy_pet(s,t) from [shop_s; team_t] pairs, sell(t) from team_t, move/combine(a,b) from pairs, freeze from the slot, reroll/end_turn from the pooled state. Map back to the 132-way ACTIONS order and apply the existing mask.
3. Value head on the pooled embedding. Registered in network.ARCHS; mlp stays the default.
4. Tests: output shapes, mask respected, and permutation equivariance of team-slot logits on a toy input.
Compare against the best size from PR 16 at equal env steps (3 seeds). Add docs/decisions/0006-entity-encoder.md (supersedes 0003-flat-mlp if it wins).
```

## 18. Behaviour-cloning warm start — `train/bc-pretrain`

Depends on: 14.

```text
Let agents/ppo/analysis/distill.py use a scripted bot as the teacher, so PPO can start from a policy that already plays sensibly.
1. --teacher bot:greedy | bot:search (agents/baselines): the target is the bot's action (cross-entropy on the masked logits), value target = Monte-Carlo return of the teacher's games. Keep DAgger (beta decay) so the student sees its own states, the bot labels them.
2. Then fine-tune with PPO via run.init_from (already supported). Add a KL-to-teacher penalty option for the first N updates (ppo.bc_kl_coef, decays to 0) so PPO doesn't wash the warm start out at once.
3. Tests: bot-teacher labels are legal under the mask; a tiny student reaches >95% agreement with greedy on a fixed state set.
Compare to PPO from scratch: env steps to reach the greedy bot's benchmark win rate, 3 seeds. Document in docs/training.md.
```

## 19. Masked DQN baseline (optional) — `train/masked-dqn-baseline`

Depends on: 13.

```text
Add an off-policy value-based baseline: n-step double DQN with dueling heads and illegal-action masking (target max taken over legal next actions only), per-round discount as in PR 13, prioritised replay optional. agents/dqn/ with its own train loop but the same env, ghost opponents, evaluation and benchmark objective as PPO, so league ratings are comparable. Config configs/experiments/dqn.yaml. Tests for the masked target and n-step return. This is the deep form of n-step SARSA/Q-learning; run it only if PR 15 shows the on-policy family stalling.
```

## 20. Expert iteration (later) — `train/expert-iteration`

Depends on: 14, 18.

```text
AlphaZero-style loop without a full game tree: the one-turn search bot (PR 14) uses the current policy as its action prior and the value head to score leaves alongside battle rollouts; the policy is trained to imitate the search's chosen actions (cross-entropy) and the value head on game outcomes; repeat. Reuse distill.py's training loop with the search as teacher. Log search-vs-raw-policy win rate each iteration; stop when it closes. Start only once PR 14's bot clearly beats PPO in the league.
```

Sources: Wolpertinger https://arxiv.org/abs/1512.07679 · DGRL https://arxiv.org/html/2602.08616v1 · MAN https://arxiv.org/abs/2209.09329 · Huge-action-space reduction https://arxiv.org/pdf/2012.10200 · SimBa https://arxiv.org/abs/2410.09754 · super-ml-pets https://github.com/andreped/super-ml-pets

## 21. Visual system documentation — `docs/system-explorer`

Depends on: nothing. Can start now; its generator and CI check keep it current as PRs 11–20 land.

```text
Add one self-contained HTML page that shows how the whole system fits together and how each part works: docs/system/index.html. The Markdown docs stay the reference; this page is the map that links into them. It must not drift from the code, so the facts in it are generated, not hand-written.

1. Generator: scripts/build_system_docs.py writes docs/system/data.json from the code itself: the action table (sap/env/actions.py ACTIONS with describe_action labels, grouped by kind, with counts), the observation layout (sap/env/observation.py observation_layout() plus the per-block fields and sizes), every config key with default and comment (agents/ppo/config.py dataclasses, grouped run/ppo/selfplay/eval/env), the metric keys (from docs/metrics.md tables), ENGINE_VERSION and fingerprint (sap/version.py), the package tree of sap/ and agents/ with each module's first docstring line, and the git commit. The HTML loads data.json inlined at build time (one file, opens from disk with no server).
2. Page sections, each with a diagram plus short prose and links to the matching docs/*.md and source files (GitHub links pinned to the commit):
   a. System map: engine (sap/) -> env (sap/env) -> rollout/PPO (agents/ppo/core) -> self-play and ghost pool (agents/ppo/selfplay, sap/ghosts.py) -> evaluation, benchmark, league (agents/ppo/evaluation) -> tuning/PBT and the server (compose.yaml, Makefile). Clicking a box scrolls to its section.
   b. One game, step by step: an animated or steppable timeline of a round: shop actions (mask, counter vs max_shop_actions), end_turn or forced end, opponent picked (ghost / random / benchmark), battle, reward, next round, game end (lives / WIN_TARGET / max_rounds). Show where rewards and discounting apply.
   c. Action space explorer: the 132 actions as a grid by kind; hovering shows the label and legality rule (sap/env/masking.py).
   d. Observation explorer: the vector as a strip of blocks (globals, team, shop pets, items) with sizes; clicking a block lists its fields and scaling.
   e. Training loop: rollout -> GAE -> PPO epochs -> eval -> checkpoint/best.pt -> ghosts added to the pool, with the config keys that control each arrow.
   f. Self-play and evaluation: ghost pool sampling (uniform / PFSP when PR 11 is merged), the fixed benchmark, ratings league (Bradley-Terry anchored on greedy = 1000).
   g. Config reference: searchable table from data.json with the precedence chain (dataclass defaults < defaults: files < experiment file < --from-trial < overrides).
   h. Decisions: list of docs/decisions/*.md with one-line summaries.
3. Diagrams: Mermaid, vendored as a pinned file under docs/system/vendor/ (no CDN, so the page works offline and doesn't change under us). Plain HTML/CSS/JS, no build step or framework. Readable in light and dark mode and printable.
4. Drift check: `make system-docs` runs the generator; CI runs it and fails if docs/system/data.json differs from the committed one (same pattern as a lockfile check). Add a test that every source path the page links to exists.
5. Link the page from README.md (top of the documentation table) and docs/architecture.md. Note in CLAUDE.md that changes to actions, observation, config or metrics must re-run `make system-docs`.
Check every file:line reference you write. Open the page locally and click through every section before finishing.
```

## 22. Tuning objective — `train/tuning-objective`

Depends on: none.

```text
Make PPO tuning cheaper and its ranking less noisy. Today a trial's value is its single best game win rate against the benchmark, and two thirds of the eval games don't count towards it.
1. eval.objective (win_rate | battle_win_rate) picks the benchmark score a run is ranked by; eval.benchmark_only skips the other eval games. Defaults keep normal runs as they are.
2. A tuning trial's value is the mean of its last 3 evals. configs/tune/ppo-core.yaml uses battle_win_rate and benchmark_only.
3. tune.py refuses to continue a study whose trials were scored differently.
Document in docs/tuning.md and a new ADR.
```

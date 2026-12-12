# How the code fits together

[← Documentation home](../README.md#documentation)

This page explains how the system works, from one pet attack up to a full training run on the
server. Read it once before changing code. The other guides tell you how to *use* each part; this
one tells you how the parts *connect*.

Unfamiliar words (ghost, seat, update, trial…) are defined in the [glossary](glossary.md).

For a visual map of the same system, open the [system explorer](system/index.html) in a browser.
It is generated from the code (`make system-docs`, `scripts/build_system_docs.py`), and it shows the
round flow, the action table, the observation layout and every config key, with links back to
this page and to the source.

## The four layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│ 4. Operations   Docker, Makefile, compose.yaml, dashboards, deploy/      │  runs it on the GPU server
├──────────────────────────────────────────────────────────────────────────┤
│ 3. Agent        agents/ppo/   PPO, self-play, evaluation, tools          │  learns to play
├──────────────────────────────────────────────────────────────────────────┤
│ 2. Environment  sap/env/      Gymnasium wrapper: actions, mask, obs      │  turns the game into numbers
├──────────────────────────────────────────────────────────────────────────┤
│ 1. Game engine  sap/          rules, shop, battle, abilities             │  the game itself, no I/O
└──────────────────────────────────────────────────────────────────────────┘
       ▲ main.py + sap/cli.py let a human play layer 1 directly
```

Each layer only depends on the ones below it. The engine knows nothing about RL. The environment
knows nothing about PPO. That is why you can play the game in a terminal, plug the env into another
RL library (e.g. sb3-contrib's `MaskablePPO`), or swap the network without touching the rules.

## Layer 1: the game engine (`sap/`)

A pure-Python model of the game. Rules are in [game-rules.md](game-rules.md).

| Module | Responsibility |
|---|---|
| `config.py` | every balance constant: lives, credits, costs, team size, slot schedule, tier unlocks |
| `game.py` | `Game`: the state machine (lives, wins, round, stage) and the action API the CLI and env call |
| `store.py` | `Store`: shop slots, credits, buy / sell / reroll / freeze / stack |
| `team.py` | `Team`: an ordered roster of up to 5 pets |
| `pets.py` | `Pet`, `PET_POOL` (loaded from `data/pets.csv`), levelling and xp |
| `items.py`, `perks.py` | food (eaten for an effect) and perks (held by a pet) |
| `events.py` | the ability system: `Trigger`, `Event`, `Context`, the `@ability` registry, the event queue |
| `abilities.py` | one decorated function per pet ability (the 60 Turtle Pack pets, plus perk handlers; Sloth has none) |
| `battle.py` | `fight(team_a, team_b)`: simultaneous strikes on copies of both teams → `BattleResult` |
| `ghosts.py` | `GhostPool`, `GhostOpponent`: saved teams used as opponents (self-play) |
| `serialize.py` | teams ↔ JSON-friendly dicts (used by ghost files and replays) |
| `errors.py` | `ActionError`: raised by any illegal action; the state is left unchanged |
| `cli.py` | the terminal interface (the only place in `sap/` that prints or reads input) |

### Design rules the engine follows

- **No `print()` or `input()` in the engine.** Methods return results or raise `ActionError`. Only
  `cli.py` talks to a human. That is what lets an agent drive the same code.
- **Data-driven content.** Pet stats come from `sap/data/pets.csv`. Behaviour comes from small
  registered functions, not one class per pet.
- **Checked against the real game.** `sap/data/reference/` pins the wiki's Turtle Pack values
  (the engine never reads it), and `tests/parity/` runs each pet's ability in a small `Context`
  scenario and compares the numbers. Any future gap is a strict xfail, listed in
  [fidelity.md](fidelity.md#parity-tests).
- **Seeded randomness.** `Game(seed=...)` owns a `random.Random`. Every shop roll, random target and
  tie-break uses it, so any game can be replayed exactly.

### How an ability fires

Every ability is a **trigger** plus an **effect**:

```python
@ability("Ant", Trigger.FAINT)
def ant(ctx, pet, ev, lv):
    """Faint -> give one random friend +L/+L."""
    for friend in ctx.random_friends(pet, 1, ev.team):
        ctx.buff(friend, lv, lv, source=pet)
```

1. Something happens: a pet faints, is bought, or the turn ends. The engine pushes an `Event` onto
   a queue.
2. The dispatcher finds every pet with an ability registered for that trigger. When several react,
   the highest attack goes first, and ties are broken by the seeded RNG.
3. Each effect acts only through `ctx` verbs (`damage`, `buff`, `summon`, `give_perk`,
   `gain_gold`, …). Those verbs can push new events (a hit causes *hurt*, a death causes *faint*),
   and the queue keeps going until it is empty.

`lv` is the level the effect acts at. It is usually the pet's level, but a Parrot (copies an
ability) or a Tiger (repeats one) can change it. Perks work the same way through `@perk_ability`.

### One round, end to end

```
Game.start()  ─►  STORE  ── buy / sell / reroll / freeze / move ... ──►  Game.end_turn()
                    ▲                                                       │
                    │       finish_shop()   end-of-turn abilities fire      │
                    │       play_battle()   fight() on copies of both teams │
                    │       record_result() wins/losses/lives, then either  │
                    └───────────── next round (new shop, 10 credits) ◄──────┘
                                   or Stage.OVER
```

`end_turn()` is split into those three steps so the environment can grab the team *between*
`finish_shop()` and `play_battle()` and save it as a ghost (see self-play below).

## Layer 2: the environment (`sap/env/`)

`SapEnv` wraps one `Game` in the Gymnasium API. `import sap.env` registers it as
`SuperAutoStrat-v0`.

| Module | Responsibility |
|---|---|
| `actions.py` | the 132 discrete actions, their labels, and `apply_action(game, a)` |
| `masking.py` | which actions are legal right now (mirrors the store rules) |
| `observation.py` | `Game` → a flat `float32` vector of 1176 numbers, plus `observation_layout()` |
| `render.py` | a text frame of the current state (used by `watch`, replays and `render_mode="ansi"`) |
| `sap_env.py` | `SapEnv`: `reset`, `step`, reward, episode limits, the opponent hook |

**One step = one shop action.** The agent never controls the battle. When it picks *end turn*, the
env runs the battle and returns the reward.

| | |
|---|---|
| Actions | `Discrete(132)`: buy pet (into a free slot or stacked onto a team pet), buy item (onto a team pet), sell, combine, move, freeze pet, freeze item, reroll, end turn. `SapEnv.describe_action(a)` gives a readable label |
| Action mask | `info["action_mask"]` / `env.action_masks()`. An illegal action changes nothing and costs `invalid_action_penalty` (−0.05). Tests check the mask against the real rules |
| Observation | globals (round, lives, wins, credits, tier, shop actions used), then 5 team pets, 7 shop pets and 6 shop items. Each slot: present flag, one-hot species / perk / item, scaled stats, frozen flag; pets also a linked flag (a level-up reward pet, see [game-rules.md](game-rules.md#levelling)) |
| Reward | +1 battle won, −1 lost, 0 draw (constructor arguments). It arrives only on the step that ends a round; shop actions earn 0 (or the invalid-action penalty) |
| Round end | the step that ran the battle sets `info["round_end"]` and `info["round_shop_actions"]` (shop actions taken that round), whether the agent picked *end turn* or `max_shop_actions` forced it (then `info["forced_end_turn"]` too). PPO discounts once per round on these steps (below) |
| Episode end | the game ends (10 wins or 0 lives). Truncated after `max_rounds` (40). A round is ended automatically after `max_shop_actions` (30), so the agent can't stall |
| Opponent | `opponent_fn(game) -> Team`. Default: a random team of the unlocked tiers. Self-play sets this to a `GhostOpponent`. Every team that fights is kept in `env.snapshots`; `info["opponent_source"]` says whose ghost was fought (−1 = random) |

## Layer 3: the PPO agent (`agents/ppo/`)

PPO written from scratch in PyTorch, one concept per module. `notebooks/PPO.ipynb` walks through it
step by step.

The modules are grouped by role. `config.py`, `train.py` and `experiments.py` sit at the top of
`agents/ppo/`; the rest live in subpackages:

```
agents/ppo/
  config.py  train.py  experiments.py
  core/         the algorithm's building blocks (below)
  selfplay/     ghost-pool glue (pool.py)
  evaluation/   evaluate, benchmark, ratings, league, validate
  analysis/     tables (DataFrames), report, datasets, distill, expert iteration
  cli/          run, tune, watch, replay
  run.py, tune.py, ...   thin entry points, so `python -m agents.ppo.<name>` keeps working
```

Each documented command (`run`, `tune`, `validate`, `watch`, `replay`, `report`, `datasets`,
`distill`, `expert`, `benchmark`, `league`) has a thin `agents/ppo/<name>.py` that runs the real module and,
when imported, is that module. `agents.ppo` re-exports the main names (`train`,
`ExperimentConfig`, `ActorCritic`, ...), and `agents.ppo.analysis` / `agents.ppo.selfplay`
re-export their modules' names.

### Core algorithm

| Module | Responsibility |
|---|---|
| `config.py` | `ExperimentConfig`: the groups `run`, `ppo` (`PPOParams`), `selfplay`, `eval`, `env`, every field with comments; `load_config` layers YAML files from `configs/` ([training.md](training.md#configuration)). `get_device()` |
| `core/network.py` | `ActorCritic`: shared MLP trunk → action logits + value V(s). Illegal actions get logit −1e9 *before* the softmax. `ARCHS` registry for other networks: `simba` (`SimbaActorCritic`), `entity` (`EntityActorCritic`) |
| `core/entity.py` | the parts of the `entity` network: a transformer over one token per pet and item slot, and pointer-style action logits ([ADR 0006](decisions/0006-entity-encoder.md)) |
| `core/diagnostics.py` | network capacity: dormant units, effective rank, parameter count (`diag/*`) |
| `core/envs.py` | N `SapEnv`s in parallel (one process each by default), optionally wrapped (`agents/baselines/labels.py`: a scripted bot's action for every state) |
| `core/rollout.py` | play T steps in every env with the current policy, filling the buffer, including each step's discount (`step_gammas`) |
| `core/buffer.py` | the (T, N) rollout storage and minibatching |
| `core/advantages.py` | GAE (a pure function), with a scalar gamma or a (T, N) tensor of per-step discounts |
| `core/losses.py` | policy loss by `ppo.algo` (PPO's clipped surrogate, or the vanilla policy gradient of the `reinforce` / `a2c` baselines), value loss, entropy bonus, KL to a teacher policy |
| `core/policies.py` | `PolicySet`: which policy plays which env (seat) |
| `core/tracking.py` | per-episode stats for logging |
| `core/checkpoints.py` | save / load / prune checkpoints |
| `selfplay/pool.py` | glue between the envs and the ghost pool |
| `selfplay/pfsp.py` | PFSP: per-policy win rates by opponent source and round bucket, sampling entropy |
| `selfplay/pbt.py` | population-based training: members and their genes, fitness, exploit/explore ([training.md](training.md#population-based-training)) |

### What happens in one update

`train()` in `train.py` repeats this `n_updates` times:

```
 1. rollout     every env plays 128 steps (8 envs × 128 = 1024 transitions)   core/rollout.py
 2. harvest     battles → PFSP win rates; teams that fought → ghost pool       selfplay/pfsp.py, pool.py
 3. push        every env gets a fresh GhostOpponent over the updated pool     selfplay/pool.py
 4. GAE         advantages and returns, discounted per round   core/advantages.py
 5. PPO step    4 epochs of minibatch gradient steps, per policy               train.py: ppo_update
                (ppo.algo reinforce / a2c: one step on the whole batch;
                ppo.bc_kl_coef: a decaying KL penalty to the warm start's policy)
 6. log         train/*, loss/*, diag/*, ghosts/*, perf/sps → TensorBoard + metrics    experiments.py
 7. every 25 updates (eval.every):
      evaluate  200 games vs random teams (fixed seeds) → eval/*, replays/     evaluation/evaluate.py
                + 200 vs the eval.benchmark ghosts → eval/bench/*              evaluation/benchmark.py
                + 200 vs the live ghost pool (+ vs imported ghosts, + head-to-head)
      save      latest.pt, best.pt (if the objective improved), ghosts/latest.jsonl
      report    the objective to Optuna (the trial's value; may prune in tuning)
 8. every 50 updates (run.checkpoint_every): update_XXXX.pt, older ones pruned
```

The numbers are the `ExperimentConfig` defaults.

**Discounting.** With `ppo.gamma_mode: round` (the default) the discount is applied once per
round, not once per env step: the rollout stores γ_t = `ppo.gamma` (0.97) on a step that ended a
round and 1.0 on a shop action, and GAE uses γ_t in both the bootstrap and the λ term (λ stays per
step). A round's value then doesn't depend on how many shop actions came before it, so stalling
until `max_shop_actions` earns nothing. `gamma_mode: step` restores the per-step discount; configs
saved before the option existed load as `step` ([ADR 0005](decisions/0005-round-discount.md)).

### Self-play with ghosts

The agent doesn't fight a live opponent. As in Super Auto Pets, at round *r* it fights a
**ghost**: a frozen copy of a team that some player built at round *r*. Nobody waits for anybody,
so self-play needs no lobby or lockstep.

```
            ┌──────────── rollout: N envs (seats) play their own games ──────────┐
            │  seat 0 (policy 0)   seat 1 (policy 0)   ...   seat N-1          │
            └─────┬──────────────────────────────────────────────────▲─────────┘
     teams that   │ harvest                                           │ push_opponents
     fought       ▼                                                   │ (GhostOpponent per seat)
            ┌─────────────────────────── GhostPool ─────────────────────────────┐
            │  per round:  recent (newest 32)  history (reservoir of 64 older)  │
            │              frozen (imported from other runs, never evicted)      │
            └────────────────────────────────────────────────────────────────────┘
```

- A ghost is drawn from the same round, or the nearest earlier round if that one is empty. Empty
  teams are never saved as ghosts.
- Opponents are at most one update old. The *history* reservoir keeps older policies around, which
  gives a league of past selves at no extra cost.
- When the pool has nothing for a round (at the start), or 5% of the time anyway
  (`random_opponent_prob`), the opponent is a random team.
- **Which ghost (`selfplay.sampling`).** The group is chosen first (frozen with
  `ghost_frozen_prob`, else history with `ghost_history_prob`, else recent). Within it,
  `uniform` (the default) takes any matching ghost. `pfsp` (prioritised fictitious self-play)
  picks a *source* first, weighted by `(1 − w)^pfsp_power`, where `w` is the seat's policy's
  running win rate against that source in the battle's round bucket (1–4, 5–8, 9+), then a ghost
  of that source. A policy meets the opponents it struggles against more often; ones it always
  beats fade out (a weight of 0) unless every source has weight 0, which falls back to uniform.
  The win rates (`WinRateTable`, `selfplay/pfsp.py`) are exponential moving averages
  (`pfsp_ema`) over battles, start at 0.5, ignore random teams, live in the main process and are
  updated after each rollout, before `push_opponents` hands each seat its policy's rates. They are
  saved as `ghosts/pfsp.json` with the pool and restored on `--resume`. A source is a policy id,
  or all frozen imports together, so PFSP only matters with `n_policies > 1`: with one policy
  every live ghost is its own. `ghosts/pfsp_entropy` shows how spread out the sampling is
  ([metrics.md](metrics.md#ghosts-the-self-play-pool)). Evaluations against the pool stay uniform.
- With `n_policies = P > 1`, env *i* is played by policy *i mod P*, and with `opponents="others"`
  each policy only fights the other policies' ghosts. Each policy gets its own PPO update on its
  own columns of the buffer.
- **Population-based training** (`pbt.enabled`, `selfplay/pbt.py`) makes those policies a
  population: each has its own `lr`, `entropy_coef`, `clip_eps`, `gae_lambda` (passed to GAE per
  seat) and `ghost_history_prob` (passed to its seats' `GhostOpponent`s). Every `pbt.interval`
  updates the members are scored (benchmark win rate + TrueSkill from a round robin among them),
  and the worst copy the best and perturb their genes. An optional exploiter's seats fight only the
  leader's ghosts ([ADR 0004](decisions/0004-pbt.md)).
- **Why evaluation is against fixed opponents.** In self-play the agent is playing itself, so its
  win rate drifts toward 50% whatever its strength. A benchmark is a frozen ghost pool built once
  from the scripted bots' teams (`agents/ppo/evaluation/benchmark.py`, [benchmarks/](../benchmarks/README.md)).
  Played on fixed seeds, it is a yardstick that doesn't move, so `eval/bench/win_rate` against it is
  the objective ([ADR 0002](decisions/0002-objective.md)). Random teams on fixed seeds (`eval/*`)
  remain a sanity floor, and the objective when no benchmark is set.
- The pool is saved as JSON lines (`ghosts/latest.jsonl`) at each eval and on exit, and restored by
  `--resume`. `selfplay.ghosts_from` imports another run's pool as *frozen* ghosts.

### The DQN baseline (`agents/dqn/`)

A second way to learn, next to PPO, for when the on-policy methods stall
([training.md](training.md#the-masked-dqn-baseline)). Only steps 1, 4 and 5 of the update differ:

```
 1. play        128 steps in every env, epsilon-greedily over the legal actions    explore.py → replay.py
                 meanwhile, once the buffer holds 20,000 transitions, every 16 env steps:
                   one gradient step on 256 replayed transitions, toward the      losses.py
                   n-step double-DQN target (legal next actions only)
                   every 1000 of them: copy the network into the target network
 2. the rest    harvest, push, log, evaluate, save: PPO's own functions
```

| Module | Responsibility |
|---|---|
| `network.py` | `DuelingQNetwork` (`run.arch: dueling`): the dueling mean over legal actions; its `distribution()` is the greedy policy, so every tool that plays checkpoints plays it as intended |
| `replay.py` | `ReplayBuffer`: a ring of (T, N) rows; n-step windows with per-step discounts that stop at the end of a game and never cross the write head |
| `losses.py` | the masked double-DQN target, one optimizer step |
| `explore.py` | epsilon-greedy over the legal actions |
| `train.py` | the loop; `check_config` refuses settings that would do nothing |
| `run.py` | the CLI, through `launch` of `agents/ppo/cli/run.py` |

What it takes from `agents/ppo/`: `core/` (envs, tracking, checkpoints, diagnostics, `step_gammas`),
`selfplay/pool.py`, `experiments.py`, and from `train.py` the objective, `open_benchmark`, `run_evals` and the
resume helpers. `agents/ppo/core/network.py` builds the Q-network by name, importing it only when asked, so
`load_checkpoint` can open a DQN checkpoint.

**Autoreset.** When a game ends, the vector env already returns the next game's first state. The buffer
stores each state once, so the row after a game's last step belongs to another game; the window's discount is
0 there, and the target ignores that state.

### Engine version

A checkpoint or ghost pool only means something under the rules it was made with. `sap/version.py`
holds `ENGINE_VERSION` and `engine_fingerprint()`, a 12-character hash of `sap/data/pets.csv`
(line endings normalised), the `ITEM_POOL` and `PERKS` definitions and the constants in
`sap/config.py`.

| Where | What is stored |
|---|---|
| ghost pool header (`GhostPool.save`) | `engine_version`, `engine_fingerprint` |
| checkpoint (`save_checkpoint`) | `engine_version`, `engine_fingerprint` |
| Optuna trial (`experiments.Run`) | user attrs `engine_version`, `engine_fingerprint` |

`sap.version.check_engine` runs in `GhostPool.load`, `GhostPool.import_frozen`, `load_weights`
and on `--resume` (each `latest*.pt` and `ghosts/latest.jsonl`), so it covers `--resume`,
`run.init_from` and `selfplay.ghosts_from`:

- same version and fingerprint: loads silently;
- different version or fingerprint: raises `EngineMismatchError`, unless
  `--allow-engine-mismatch` (`run.allow_engine_mismatch`) turns it into a warning;
- no stamp (saved before versioning): loads with a warning.

`GhostPool.read` and `load_checkpoint` don't check: they back the inspection tools (`watch`,
`replay`, `analysis`, `datasets`, a distillation teacher).

**Rule: any change to `pets.csv`, items, perks or `sap/config.py` needs an `ENGINE_VERSION` bump.**
The fingerprint catches data edits even without a bump, but not ability code: a change to how an
ability behaves in `sap/abilities.py` needs a bump too.

### Tooling around the loop

| Module | Responsibility | Command |
|---|---|---|
| `experiments.py` | `Run`: one Optuna trial + TensorBoard + `metrics.jsonl`; `load_runs()`, `load_metrics()` | |
| `cli/run.py` | one long, resumable run from the terminal | `python -m agents.ppo.run` |
| `cli/tune.py` | Optuna hyperparameter search | `python -m agents.ppo.tune` |
| `cli/sweep.py` | train a fixed list of variants × seeds | `python -m agents.ppo.sweep` |
| `cli/replay.py` | summarise or step through recorded eval games | `python -m agents.ppo.replay` |
| `cli/watch.py` | watch a policy play a new game live | `python -m agents.ppo.watch` |
| `evaluation/evaluate.py` | full games with every decision recorded (replays); head-to-head between policies | |
| `evaluation/benchmark.py` | fixed benchmark ghost pools: build, inspect, score | `python -m agents.ppo.benchmark` |
| `evaluation/ratings.py` | Bradley–Terry (Elo scale, anchored) with bootstrap intervals; online TrueSkill | |
| `evaluation/league.py` | ratings league: registry, Swiss scheduling, `matches.jsonl`, `ratings.csv`, win-rate matrix | `python -m agents.ppo.league` |
| `evaluation/validate.py` | rerun the top tuning trials with more seeds | `python -m agents.ppo.validate` |
| `analysis/tables.py` | replays and ghost pools as pandas DataFrames (`from agents.ppo.analysis import load_run`) | |
| `analysis/report.py` | one self-contained HTML report per run | `python -m agents.ppo.report` |
| `analysis/datasets.py` | logged rollouts and a battle table for other models | `python -m agents.ppo.datasets` |
| `analysis/distill.py` | train a new network to imitate a trained one, or a scripted bot (`analysis/cloning.py`) | `python -m agents.ppo.distill` |
| `analysis/guided_search.py` | `GuidedSearchBot`: the turn-search bot with the policy as action prior and V(s) added to its battle scores | |
| `analysis/expert.py` | expert iteration: the guided search teaches the network it is guided by, repeatedly ([below](#expert-iteration)) | `python -m agents.ppo.expert` |

#### Expert iteration

```
 env workers (one search + one CPU copy of the network each)       trainer
   GuidedSearchBot labels every state  ── obs, mask, label ──►  cloning.BotGames → cloning.fit
   set_network, then label again       ◄── new weights ───────  (cross-entropy, value MSE)
   evaluate_search: its share of the games ── records ───────►  gap to the raw policy → stop?
```

- `SearchBot` (`agents/baselines/search.py`) has two hooks, `action_prior` and `leaf_bonus`, that do nothing by
  default. `GuidedSearchBot` fills them in on the PPO side, so `agents/baselines/` still doesn't import torch.
- The worker side is `ExpertEnv`, a `BotLabels` wrapper whose bot is the guided search. The trainer reaches it
  through `envs.call`. Weights travel as NumPy arrays, and each worker process uses one torch thread.
- The games, value targets, loss and training steps are the ones `distill.py` uses for a bot teacher.

The notebook walkthrough is `notebooks/PPO.ipynb`; it changes to the repo root in its first cell.
Tests mirror the layers: `tests/engine/`, `tests/env/`, `tests/agent/` and `tests/parity/`.

## Layer 4: operations

Training runs in Docker on a GPU server you reach over SSH. The full setup is in
[deploy/README.md](../deploy/README.md).

```
laptop ── git push ──► GitHub (CI: tests + smoke train) ──► server: git pull, make up
   ▲                                                                   │
   └──── ssh tunnel: TensorBoard :6006, Optuna dashboard :8080 ◄───────┘
```

| File | Role |
|---|---|
| `Dockerfile` | the image: Python 3.13, the locked dependencies (`uv sync --frozen`), the code |
| `compose.yaml` | three services: `train` (always `run.py --resume`, restarts on failure, GPU), `tensorboard`, `optuna-dashboard` |
| `Makefile` | the commands you type on the server (`make help`). Also refuses to run train / tune / validate at the same time |
| `.env` (from `.env.example`) | which run to train and with which settings |
| `deploy/check-host.sh` | preflight check: driver, Docker, GPU visible inside containers |
| `.github/workflows/ci.yml` | tests and a 2-update training smoke test on every push |

**Why it survives crashes.** The `train` service always passes `--resume`. A fresh name starts
from scratch, a crashed run continues from `latest.pt`, and a finished run exits with "nothing to
do". Docker restarts it on failure and after a reboot, but not after `make stop`.

## Where everything is written

```
runs/
  optuna.db               every run, tuning trial and validation rerun (Optuna studies)
  <run>/
    config.yaml           the resolved ExperimentConfig (older runs: config.json)
    metrics.jsonl, tb/    one line / TensorBoard point per update
    checkpoints/          latest.pt, best.pt, update_XXXX.pt (+ _p1, _p2 … per extra policy)
    replays/              recorded eval games (one .jsonl per eval, one folder per eval kind)
    ghosts/               the self-play ghost pool (latest + one snapshot per eval)
    rollouts/             raw rollouts, only with run.log_rollouts_every
    report.html           written by agents.ppo.report
```

Details of each file: [training.md](training.md#what-a-run-writes) and
[analysis.md](analysis.md#what-a-run-stores).

## Extending the code

| You want to… | Do this |
|---|---|
| change a balance number | edit `sap/config.py` |
| add or change a pet's stats | edit its rows in `sap/data/pets.csv` (one row per level); if it closes a parity gap, remove its xfail in `tests/parity/` |
| give a pet an ability | add an `@ability("Name", Trigger.X)` function in `sap/abilities.py`, acting only through `ctx` |
| add food or a perk | food: `ITEM_POOL` in `sap/items.py`. Perk: its data in `PERKS` (`sap/perks.py`); damage-changing perks are applied by the engine, other behaviour goes in an `@perk_ability` function in `sap/abilities.py` |
| change what the agent sees | `sap/env/observation.py` (the observation size changes, so old checkpoints won't load) |
| add an action | `sap/env/actions.py` and its legality in `sap/env/masking.py` (the action count changes, too) |
| try another learning algorithm | follow `agents/dqn/`: its own loop around PPO's envs, ghost pool, `run_evals`, checkpoints and `Run`, a config group in `agents/ppo/config.py`, and a network in `ARCHS` |
| try a new network | add a constructor to `ARCHS` in `agents/ppo/core/network.py`, then `run.arch=<name>` |
| add a hyperparameter | a field in its group in `agents/ppo/config.py` (e.g. `PPOParams`), and its old flat name in `FLAT_KEYS` comes for free; it is then settable from YAML and as `group.key=value` |
| set up an experiment | a YAML file in `configs/experiments/` with `defaults: [../base.yaml]` and the keys that differ; `python -m agents.ppo.run --config <file>` |
| compare a list of configs | a file in `configs/sweeps/` with a `sweep:` section; `python -m agents.ppo.sweep --config <file>` |
| log a new metric | add it to the `metrics` dict in `train.py`; it goes to TensorBoard and `metrics.jsonl` |

After changing rules, the action space or the observation: bump `ENGINE_VERSION` in
`sap/version.py` (see [Engine version](#engine-version)), run the tests (`python -m pytest`), and
start a **new** run name. Old checkpoints and curves were made under the
old rules and can't be continued or compared.

# Metrics reference

Every scalar that a training run logs to TensorBoard and `runs/<run>/metrics.jsonl`
(`Run.log`, `agents/ppo/experiments.py:243`), with its exact definition. Each entry was checked
against the code at the given `file:line`. [monitoring.md](monitoring.md) explains which of them to
watch.

Terms used below:

- **Game**: one episode. It ends when the agent reaches `WIN_TARGET` = 10 wins
  (`sap/config.py:7`), runs out of lives, or is truncated after `max_rounds` = 40 rounds
  (`sap/env/sap_env.py:111`).
- **Battle**: one round's fight. Each battle is a win, a loss or a draw (`sap/game.py:142`).
- **Update**: one rollout of `batch_size = n_envs × n_steps` env steps (`agents/ppo/config.py:262`),
  then the PPO epochs.
- **Random team**: `game.make_opponent()`, the default opponent when `SapEnv` has no
  `opponent_fn` (`sap/env/sap_env.py:141`).

## `train/*`: games finished during the update

Computed by `summarize_episodes` (`agents/ppo/core/tracking.py:28`) and called once per policy at
`agents/ppo/train.py:425`. Policy 0 logs `train/<key>`. With `n_policies > 1`, policy *p* logs
`train/p{p}/<key>` and counts only the games played in its own seats (`agents/ppo/train.py:424`).

> **Caveat:** `train/*` only counts games that **ended inside this update**: the episodes the
> tracker pops at `agents/ppo/train.py:404` (`EpisodeTracker.pop`, `agents/ppo/core/tracking.py:103`).
> Games still running when the rollout stops count toward a later update. If no game ended, the
> keys are missing for that update. Long games are therefore under-represented in short rollouts,
> and the sample size is `train/episodes`, not `n_envs`.

| Key | Definition | Unit | Averaged over | Opponent |
|---|---|---|---|---|
| `train/episodes` | number of games that ended this update (`tracking.py:35`) | count | (a count, not a mean) | the training opponents |
| `train/ret` | undiscounted sum of rewards over the whole game, including invalid-action penalties (`tracking.py:77`, `:93`) | reward | games ended this update | " |
| `train/length` | env steps in the game (shop actions plus end turns) (`tracking.py:78`, `:93`) | steps | " | " |
| `train/win_rate` | share of games that reached `WIN_TARGET` wins (`tracking.py:34`, `:95`) | fraction 0–1 | " | " |
| `train/wins` | battles won in the game (`tracking.py:96`) | battles per game | " | " |
| `train/losses` | battles lost in the game (`tracking.py:96`) | battles per game | " | " |
| `train/lives` | lives left when the game ended (`tracking.py:97`) | lives | " | " |
| `train/rounds` | store round the game ended in (`tracking.py:99`) | rounds | " | " |

The round keys below count **rounds**, not games: every round that ended (in a battle) during this
update, including rounds of games still running. `EpisodeTracker` collects them from
`info["round_shop_actions"]` / `info["forced_end_turn"]` (`agents/ppo/core/tracking.py:87`, set at
`sap/env/sap_env.py:140` and `:108`), popped at `agents/ppo/train.py:404` and summarised per policy by
`summarize_rounds` (`agents/ppo/core/tracking.py:39`, called at `agents/ppo/train.py:427`). Missing if no
round ended.

| Key | Definition | Unit | Averaged over | Opponent |
|---|---|---|---|---|
| `train/shop_actions_per_round` | shop actions (every non-*end turn* step, invalid ones included) taken before the battle (`tracking.py:46`) | actions / round | rounds ended this update | the training opponents |
| `train/shop_actions_per_round_p90` | 90th percentile of the same (`tracking.py:47`) | actions / round | " | " |
| `train/shop_actions_per_round_max` | maximum of the same; at most `env.max_shop_actions` (30) (`tracking.py:48`) | actions / round | " | " |
| `train/forced_end_turn_rate` | share of rounds ended by `max_shop_actions` instead of the agent's *end turn* (`tracking.py:49`). A rising rate means the policy stalls | fraction 0–1 | " | " |

Training opponents: with `opponent="random"` every battle is against a random team. With
`opponent="ghosts"` a seat fights a `GhostOpponent` over the live pool (`agents/ppo/selfplay/pool.py:60`).
It mixes `ghost_history_prob`, `random_opponent_prob` and `ghost_frozen_prob`, falls back to a
random team when the pool has nothing for that round (`sap/ghosts.py:321`), and with
`opponents="others"` only fights other policies' ghosts and imports (`agents/ppo/selfplay/pool.py:50`).
Within the chosen group the ghost is uniform, or with `sampling="pfsp"` weighted by source
(see `ghosts/pfsp_entropy` below).
Draws are not tracked in training (no `train/draws`).

Related: when no eval has run, the Optuna value falls back to `train/wins / (train/wins + train/losses)`
from the last update (`agents/ppo/experiments.py:248`). Because draws are not tracked, this
slightly overstates the battle win rate.

## `loss/*`: PPO update diagnostics

Computed in `ppo_update` (`agents/ppo/train.py:125`). Each value is the **mean over every
minibatch of every epoch** (`n_epochs × minibatches`) (`agents/ppo/train.py:182`), except
`explained_var`. With several policies, policy *p* logs `loss/p{p}/*` and uses only its own env
columns (`agents/ppo/train.py:421`).

| Key | Definition | Unit | `file:line` |
|---|---|---|---|
| `loss/policy` | by `ppo.algo`, with normalised advantages when `normalize_advantage`. `ppo`: −L^CLIP, the negated clipped surrogate `-mean(min(r·A, clip(r, 1±ε)·A))`. `reinforce`, `a2c`: `-mean(log π(a∣s)·A)`. The two are on different scales: don't compare them across algos | dimensionless (`ppo`), nats (others) | `agents/ppo/train.py:147`, `agents/ppo/core/losses.py:22`, `:49` |
| `loss/value` | `mean((V(s) − R)²)`, R = GAE returns (no value clipping) | reward² | `agents/ppo/train.py:148`, `agents/ppo/core/losses.py:75` |
| `loss/entropy` | mean entropy of the masked action distribution | nats | `agents/ppo/train.py:149`, `agents/ppo/core/losses.py:79` |
| `loss/approx_kl` | k3 estimator `mean((r − 1) − log r)` of KL(old ‖ new), from the log-probs computed **before** each minibatch's optimizer step | nats | `agents/ppo/train.py:172` |
| `loss/clip_frac` | share of samples with `|r − 1| > clip_eps` | fraction 0–1 | `agents/ppo/train.py:173` |
| `loss/bc_kl` | KL(teacher ‖ policy) over the legal actions, the teacher being the frozen `run.init_from` network: how far the policy has moved from its warm start. Only while the penalty is on (`ppo.bc_kl_coef` > 0 and update < `ppo.bc_kl_updates`) | nats | `agents/ppo/train.py:154`, `agents/ppo/core/losses.py:84` |
| `loss/bc_kl_coef` | the penalty's coefficient at this update, `bc_kl_coef × (1 − update / bc_kl_updates)` (a value, not a mean). Missing once it has reached 0 | dimensionless | `agents/ppo/train.py:184`, `agents/ppo/config.py:88` |
| `loss/explained_var` | `1 − Var(R − V) / Var(R)` over the **whole rollout buffer** (this policy's columns), using the values stored during the rollout, not the updated network. NaN if `Var(R) = 0` | dimensionless (≤ 1) | `agents/ppo/train.py:187`–`189` |

## `diag/*`: network capacity

Whether the network is too small, too big, or losing plasticity. `diag/grad_norm` is logged every
update; the rest at each eval (every `eval.every` updates and the last one,
`agents/ppo/train.py:444`), by `network_diagnostics` (`agents/ppo/core/diagnostics.py:70`). They
are measured on the observations of the rollout just trained on, after its PPO update: at most 2048
of them, evenly spaced (`MAX_SAMPLES`). With several policies, policy *p* logs `diag/p{p}/*` on its
own seats. Measuring changes neither the network nor the random state.

| Key | Definition | Unit | `file:line` |
|---|---|---|---|
| `diag/dormant/l0`, `/l1`, ... | dormant share of hidden layer *i* (counted from the input): units whose mean absolute activation is at most 0.025 × the layer's mean (Sokar et al. 2023). An all-zero layer counts as 1. For `simba`, layer *i* is the wide layer inside block *i*; for `entity`, see below | fraction 0–1 | `agents/ppo/core/diagnostics.py:25` |
| `diag/dormant/v0`, `/v1`, ... | the same for the value head's own trunk. Only with `run.shared_trunk=false` | fraction 0–1 | `agents/ppo/core/diagnostics.py:25` |
| `diag/dormant_frac` | dormant units / units, over all those layers | fraction 0–1 | `agents/ppo/core/diagnostics.py:70` |
| `diag/srank` | effective rank of the last hidden layer (the policy head's input): the smallest *k* whose *k* largest singular values hold 99% of their sum (srank, δ = 0.01). Not centred. For `entity`, see below | directions | `agents/ppo/core/diagnostics.py:35` |
| `diag/srank_frac` | `srank / min(samples, layer width)`. Use this one to compare widths | fraction 0–1 | `agents/ppo/core/diagnostics.py:70` |
| `diag/srank_value`, `diag/srank_value_frac` | the same for the value head's input. Only with `run.shared_trunk=false` | directions, fraction | `agents/ppo/core/diagnostics.py:70` |
| `diag/params` | trainable parameters (also the Optuna user attr `n_params`) | count | `agents/ppo/core/diagnostics.py:45` |
| `diag/grad_norm` | gradient norm over all parameters **before** clipping to `ppo.max_grad_norm`, mean over every minibatch of every epoch | dimensionless | `agents/ppo/train.py:166`, `:185` |

The `entity` network applies its layers to each of its 19 tokens, so there a sample is one token of one
observation, not one observation:

- **Dormancy** is pooled over the tokens. `l0` to `l2` are the pet, item and globals MLPs, then one layer per
  transformer layer (its wide layer), then the five pair layers of the policy head: `buy_pet` into a free
  slot, `buy_pet` onto a pet, `buy_item`, `combine`, `move`. At `run.hidden=[128,128]` that is `l3`–`l4` and
  `l5`–`l9`.
- **`srank`** is the rank of the encoder's output, the embeddings of all entities. `srank_value` is measured
  on the pooled embedding, one per observation.

Four more belong to the same picture and are already logged every update, so they have no `diag/`
copy: `loss/explained_var`, `loss/entropy`, `loss/approx_kl` and `loss/clip_frac` (above).

### Reading them: too small, too big, or losing plasticity

One run can't answer this; compare sizes at equal env steps with the capacity sweep
([training.md](training.md#sweeps)).

| Verdict | Signs |
|---|---|
| **Too small** | `loss/explained_var` and `eval/bench/win_rate` both level off low, and both rise with width |
| **Too big, or losing plasticity** | over training, `diag/dormant_frac` grows and `diag/srank_frac` falls while the win rate stalls, and a smaller or SimBa network matches it at less cost |
| **About right** | the next size up gains nothing beyond the spread over seeds, and dormancy and rank stay flat |
| **Not a capacity problem** | every size levels off at the same win rate with healthy diagnostics: look at exploration (`loss/entropy`), the opponents or the observation instead |

- **Trends matter more than levels.** Some dormant units and a drop in rank early in training are
  normal, and the levels differ between architectures.
- **Check the step size before you blame the size.** All variants share one learning rate, and the
  same rate moves a SimBa policy further per update than an MLP (a higher `loss/approx_kl`). If a
  variant's KL or `loss/clip_frac` is far above the others', retune `ppo.lr` for it first.
- `diag/grad_norm` far above `ppo.max_grad_norm` means clipping sets the step on most updates.

With `ppo.algo` `reinforce` or `a2c` there is one optimizer step per update, so `loss/approx_kl` and
`loss/clip_frac` compare the policy with itself and are always about 0. They say nothing about the step
size there.

## `dqn/*`: the masked DQN baseline

Logged by `python -m agents.dqn.run` ([training.md](training.md#the-masked-dqn-baseline)) instead of `loss/*`. The
other keys keep their names and definitions and come from the same functions: `train/*`
(`agents/dqn/train.py:244`), `ghosts/pool_size` and `ghosts/random_frac` (`agents/dqn/train.py:248`), `perf/sps`
(`agents/dqn/train.py:246`, the gradient steps included), `eval/*` (`agents/dqn/train.py:254`) and `diag/*`
(`agents/dqn/train.py:253`, on the newest observations). Some read differently:

- `train/*` is the **ε-greedy** play of the training games, so it lags `eval/*`, which is the greedy policy. Early
  on, random shopping also gives long rounds and a high `train/forced_end_turn_rate`.
- `diag/srank` is measured on the advantage head's input.
- `diag/grad_norm` is clipped at `dqn.max_grad_norm`.

The first four are the mean over this update's gradient steps, each measured before the step. They, and
`diag/grad_norm`, are missing while the buffer holds fewer than `dqn.learning_starts` transitions, at the start and
after a `--resume`.

| Key | Definition | Unit | `file:line` |
|---|---|---|---|
| `dqn/loss` | Huber loss between Q(s, a) and the n-step double-DQN target: half the squared error up to 1, linear beyond | reward² below 1 | `agents/dqn/losses.py:33` |
| `dqn/td_error` | mean absolute error between the two | reward | `agents/dqn/losses.py:41` |
| `dqn/q` | mean Q(s, a) of the replayed actions | reward (a discounted return) | `agents/dqn/losses.py:42` |
| `dqn/target` | mean target: the n-step reward sum plus the discounted target-network value of the online network's best legal next action (`double_q_target`) | reward | `agents/dqn/losses.py:42`, `:11` |
| `dqn/epsilon` | the chance of a random legal action at the end of the update (`DQNConfig.epsilon_at`, `agents/ppo/config.py:209`) | fraction 0–1 | `agents/dqn/train.py:242` |
| `dqn/replay_size` | transitions in the replay buffer, all envs together | count | `agents/dqn/train.py:242`, `agents/dqn/replay.py:69` |
| `dqn/env_steps` | env steps played since the run began, resumes included | count | `agents/dqn/train.py:243` |
| `dqn/grad_steps` | gradient steps taken since the run began. The target network is copied every `dqn.target_update_every` of them | count | `agents/dqn/train.py:243` |

## `ghosts/*`: the self-play pool

Logged only when `opponent="ghosts"` (`agents/ppo/train.py:433`).

| Key | Definition | Unit | Averaged over | `file:line` |
|---|---|---|---|---|
| `ghosts/pool_size` | ghosts in the pool after this update's harvest: recent + history + frozen, every round (`GhostPool.__len__`, `sap/ghosts.py:210`) | ghosts | (a count) | `agents/ppo/train.py:434` |
| `ghosts/random_frac` | share of this update's battles fought against a random team instead of a ghost (`opponent_source == RANDOM_SOURCE`) | fraction 0–1 | every battle in the rollout, all seats and policies pooled. Missing if there were no battles | `agents/ppo/train.py:436`, `agents/ppo/selfplay/pool.py:79` |
| `ghosts/pfsp_entropy` | how spread out opponent sampling is over ghost sources: the Shannon entropy of the chance of meeting each **live** source (recent + history ghosts of that round bucket that the policy may fight). With `sampling="uniform"` the chances follow each source's ghost count; with `"pfsp"` they are the PFSP weights `(1 − win rate)^pfsp_power`, normalised (`source_probs`, `agents/ppo/selfplay/pfsp.py:90`). 0 = one source only; `log n` = n sources met equally. Frozen imports (a single source, drawn by `ghost_frozen_prob`) and the round fallback are left out. With `n_policies = 1` every live ghost is source 0, so it is 0 | nats | mean over policies × round buckets (`r1-4`, `r5-8`, `r9+`) that hold live ghosts the policy may fight. Missing if none do | `agents/ppo/train.py:437`–`439`, `agents/ppo/selfplay/pfsp.py:108` |

The PFSP win rates behind it are not logged as scalars; they are saved each eval and on exit to
`ghosts/pfsp.json` (`WinRateTable`, `agents/ppo/selfplay/pfsp.py:33`): per (policy, opponent source,
round bucket), an exponential moving average over battles (`rate += pfsp_ema × (score − rate)`,
score 1 / 0.5 / 0 for win / draw / loss; random-team battles skipped), starting at 0.5. They are
updated from every battle of the rollout, before the next opponents are pushed (`agents/ppo/train.py:406`).

## `perf/sps`

| Key | Definition | Unit | `file:line` |
|---|---|---|---|
| `perf/sps` | `batch_size / wall time` from the start of the rollout to the end of the PPO update(s). The time includes rollout saving, the harvest and GAE, but not the evaluation that follows | env steps / s | `agents/ppo/train.py:397`, `:430` |

## `eval/*`: policy 0 vs random teams (the sanity floor)

Every `eval.every` updates and at the last update, `evaluate` plays `eval.episodes` (default 200)
games with **policy 0** on fixed seeds `seed + 10000 + i` (`agents/ppo/evaluation/evaluate.py:170`). It samples
actions, or takes the argmax when `eval_greedy`. The opponent is a **random team** in every battle
(`agents/ppo/train.py:523`). The keys come from `summarize_records` (`agents/ppo/evaluation/evaluate.py:248`).

> **Caveat:** `eval/battle_win_rate` **pools battles across all eval games**: total battles won
> divided by total battles (wins + losses + **draws**) (`agents/ppo/evaluation/evaluate.py:252`, `:259`).
> It is not a mean of per-game rates, so long games weigh more, and draws count against it.

| Key | Definition | Unit | Averaged over | `file:line` |
|---|---|---|---|---|
| `eval/battle_win_rate` | Σ wins / Σ (wins + losses + draws). **The objective only when no benchmark is set** (`LEGACY_OBJECTIVE`, `agents/ppo/train.py:103`; `objective_for`, `agents/ppo/train.py:109`); otherwise a sanity floor | fraction 0–1 | battles pooled across eval games | `agents/ppo/evaluation/evaluate.py:259` |
| `eval/win_rate` | share of games that reached `WIN_TARGET` wins | fraction 0–1 | eval games | `agents/ppo/evaluation/evaluate.py:256` |
| `eval/wins` | battles won per game | battles | eval games | `agents/ppo/evaluation/evaluate.py:260` |
| `eval/losses` | battles lost per game | battles | eval games | `agents/ppo/evaluation/evaluate.py:261` |
| `eval/rounds` | `game.round` when the game ended | rounds | eval games | `agents/ppo/evaluation/evaluate.py:262` |
| `eval/ret` | sum of rewards over the game | reward | eval games | `agents/ppo/evaluation/evaluate.py:263` |
| `eval/steps_per_round` | Σ steps / Σ rounds | steps / round | pooled across eval games | `agents/ppo/evaluation/evaluate.py:264` |
| `eval/invalid_rate` | share of steps whose action raised `ActionError` (should be ~0: the mask mirrors the rules) | fraction 0–1 | every step of every eval game, pooled | `agents/ppo/evaluation/evaluate.py:265` |
| `eval/shop_actions_per_round`, `eval/shop_actions_per_round_p90`, `eval/shop_actions_per_round_max` | shop actions taken before each battle (`StepRecord.round_shop_actions` on the step that ended the round), as in `train/` above | actions / round | rounds pooled across eval games | `agents/ppo/evaluation/evaluate.py:253`–`254`, `agents/ppo/core/tracking.py:39` |
| `eval/forced_end_turn_rate` | share of eval rounds ended by `max_shop_actions` | fraction 0–1 | rounds pooled across eval games | `agents/ppo/evaluation/evaluate.py:254` |

Every other `summarize_records` prefix (`eval/bench/`, `eval/vs_ghosts/`, ...) gets the same four
round keys. Replays saved before this change have no round data, so the keys are missing for them.

Draws are used in `battle_win_rate`'s denominator but are not logged on their own.

## `eval/bench/*`: policy 0 vs the benchmark (the objective)

Logged only when `cfg.eval.benchmark` names a benchmark file (`eval.benchmark`,
[benchmarks/README.md](../benchmarks/README.md)). At each eval, right after `eval/*`,
`evaluate_benchmark` plays `eval.episodes` games with policy 0
(`agents/ppo/train.py:527`, `agents/ppo/evaluation/benchmark.py:146`). The opponent in every battle is a ghost
from the benchmark: `GhostOpponent(pool, frozen_prob=1.0)` (`agents/ppo/evaluation/benchmark.py:157`), taken
from the battle's round or the nearest earlier round that has one. The seeds are
`0 + 10000 + i` for every run, whatever its `seed` (`BENCH_SEED`, `agents/ppo/evaluation/benchmark.py:36`), so
all runs on one benchmark play the same games. The replays go to `replays/bench/update_XXXX.jsonl`.

The keys are the `summarize_records` keys with prefix `eval/bench/`, so `eval/bench/win_rate`,
`eval/bench/battle_win_rate`, `eval/bench/wins` and the rest have the definitions in the table
above. With `eval.objective=battle_win_rate` the objective is `eval/bench/battle_win_rate` instead; tuning
uses that, averaged over a trial's last 3 evals ([ADR 0007](decisions/0007-tuning-objective.md)). With
`eval.benchmark_only=true` these are the only `eval/*` keys logged. Two keys need a note:

| Key | Definition | Unit | Averaged over | `file:line` |
|---|---|---|---|---|
| `eval/bench/win_rate` | share of benchmark games that reached `WIN_TARGET` wins. **The objective** by default (`BENCH_OBJECTIVE`, `agents/ppo/train.py:100`): reported to Optuna and used to pick `best.pt` (`agents/ppo/train.py:452`) | fraction 0–1 | benchmark games | `agents/ppo/evaluation/evaluate.py:256` |
| `eval/bench/battle_win_rate/r1-4`, `/r5-8`, `/r9+` | Σ wins / Σ (wins + losses + draws) over the battles fought in rounds 1–4, 5–8 and 9 or later. Left out when no battle fell in the bucket | fraction 0–1 | battles in the bucket, pooled across benchmark games | `agents/ppo/evaluation/benchmark.py:134` |

A benchmark is valid only for the engine it was built under. `load_benchmark` refuses any other
engine version or fingerprint, even with `--allow-engine-mismatch` (`agents/ppo/evaluation/benchmark.py:128`).
Reference scores of the scripted bots on each benchmark are in
[benchmarks/README.md](../benchmarks/README.md#reference-scores). On `bench-v1`, `greedy` wins
0.765 of games.

### Scripted bots vs random teams

The scripted bots ([training.md](training.md#scripted-baseline-bots)) report the same
`summarize_records` keys against random teams (`python -m agents.baselines.play`). They are
reference points for `eval/*`, and a sanity check: if a bot's numbers move a lot without an
engine change, something in the engine or the env broke. These figures were measured with
`--games 300 --seed 0` on `ENGINE_VERSION` 3:

| Bot | `eval/win_rate` (games) | `eval/battle_win_rate` | `eval/rounds` | `eval/invalid_rate` |
|---|---|---|---|---|
| `greedy` | 1.00 | 0.83 | 12.0 | 0 |
| `stacker` | 0.98 | 0.81 | 12.2 | 0 |
| `buy_one` | 0.04 | 0.25 | 10.9 | 0 |

How to read these against a policy's `eval/*`:
- **Random teams are a weak opponent.** Any sensible shopping beats them, so a policy should
  approach greedy's numbers before vs-random results tell you anything. Beyond that point, compare
  policies against ghosts or bots instead.
- **buy_one is the floor.** A trained policy below buy_one has not learned to shop.
- **Expect changes with the engine.** Re-measure after every `ENGINE_VERSION` bump.

### The turn-search bot's scores

`search` ([training.md](training.md#the-turn-search-bot)) is too strong for random teams to say
anything, so its reference is the benchmark. It scores its plans against a ghost pool of its own, and
the default pool is `bench-v1`, which is also the opponent here. That gives it a look at the test.
The fair number uses a separate pool, built from the same three bots on env seeds 5000–5499:

```bash
python -m agents.ppo.benchmark build --out scout.jsonl --seed 5000 --no-readme
```

`bench-v1`, default settings, `ENGINE_VERSION` 3. **The `search` rows are partial**: the first 35
benchmark games (seeds 10000–10034). The `greedy` row is the first 100 (seeds 10000–10099):

| Bot | Plans against | Games | `eval/bench/win_rate` | `eval/bench/battle_win_rate` | r1-4 | r5-8 | r9+ | `eval/bench/rounds` |
|---|---|---|---|---|---|---|---|---|
| `search` | separate pool (the fair one) | 35 | 1.000 | 0.895 | 0.857 | 0.886 | 0.955 | 11.2 |
| `search` | `bench-v1` itself | 35 | 1.000 | 0.873 | 0.800 | 0.886 | 0.942 | 11.5 |
| `greedy` | | 100 | 0.770 | 0.666 | 0.598 | 0.642 | 0.738 | 13.1 |

- **`search` won all 35 games with either pool**, so use `eval/bench/battle_win_rate` to compare it
  with anything strong: the game win rate is at its ceiling.
- **Planning against the benchmark's own ghosts shows no advantage so far.** The two rows differ by
  less than 35 games can resolve.

Still to run: the full 100 games per row, about an hour each on one core. The `bench-v1` row:

```bash
python -m agents.ppo.benchmark eval benchmarks/bench-v1.jsonl bot:search --episodes 100
```

The fair row, with the `scout.jsonl` built above:

```python
from agents.baselines import make_bot
from agents.ppo.evaluation.benchmark import evaluate_benchmark, load_benchmark

pool, _ = load_benchmark("benchmarks/bench-v1.jsonl")
metrics, _ = evaluate_benchmark(make_bot("search", ghosts="scout.jsonl"), pool, 100)
print(metrics)
```

Speed, from `python -m agents.baselines.play --bot search` on one laptop core that other jobs were
also using:

| Settings | Actions/sec | ms per turn (mean) | ms per turn (max) |
|---|---|---|---|
| defaults, 5 games | 2.4 | 2600 | 8000 |
| `--budget-ms 500`, 3 games | 11.2 | 510 | 520 |

- **Actions/sec** = actions chosen / seconds spent inside `Bot.act`, the end of turn included. The
  env's steps and real battles are not counted.
- **ms per turn** = seconds spent inside `Bot.act` in one round. A plan covers several actions, so
  most of a turn's time falls on its first action.

## Self-play evaluations

These run at the same time as `eval/*`, only when `opponent="ghosts"`
(`selfplay_evals`, `agents/ppo/train.py:539`). They use the same seeds, the same number of games
and the same keys as `eval/*` (`summarize_records` with prefix `eval/<kind>/`,
`agents/ppo/train.py:563`), so every definition above applies. Only the opponent changes. The
battle-pooling caveat holds for each `.../battle_win_rate`.

| Prefix | Opponent | When | `file:line` |
|---|---|---|---|
| `eval/vs_ghosts/*` | the live pool, restricted to the ghosts policy 0 may train against (`opponent_sources`). Sampled as `GhostOpponent` defaults: uniform even when training uses `sampling="pfsp"`, no forced history, frozen or random draws, so recent ghosts first, then history, then frozen, from the battle's round or the nearest earlier one. Random team only if nothing matches | every self-play eval | `agents/ppo/train.py:551`–`553` |
| `eval/vs_imported/*` | only the frozen ghosts imported with `ghosts_from` (`IMPORTED_SOURCE`, `frozen_prob=1.0`). A fixed opponent set, comparable across runs that import the same pool | when the pool holds frozen ghosts | `agents/ppo/train.py:554`–`558` |
| `eval/h2h_p0_vs_p1/*` | policy 1's ghosts: policy 1 first plays `eval.episodes` games vs random teams on seeds `seed + 15000 + i`, and every team it fought with becomes a ghost. Policy 0 then plays its eval games against that pool | `n_policies > 1` | `agents/ppo/train.py:559`–`560`, `agents/ppo/evaluation/evaluate.py:226` |

Against a pool of its own recent teams, `eval/vs_ghosts/battle_win_rate` drifts toward ~50% by
design. Use `eval/bench/*` to compare strength over time and across runs.

## `pbt/*`: population-based training

Logged only with `pbt.enabled`, at the updates where the PBT step runs (every `pbt.interval`
updates, `agents/ppo/train.py:431`), after the PPO step and before that update's evaluation. Built
by `pbt_metrics` (`agents/ppo/train.py:480`) from `population_fitness`
(`agents/ppo/selfplay/pbt.py:189`). The fitness is measured **before** the exploit step (the weights
that earned it); the genes and `parent` are **after** it. Every game uses fixed seeds, so steps are
comparable over time. The same values, plus every member's lineage and the exploit events, are in
`runs/<run>/pbt.jsonl` ([training.md](training.md#population-based-training)).

| Key | Definition | Unit | Averaged over | `file:line` |
|---|---|---|---|---|
| `pbt/p{i}/bench_win_rate` | member *i*'s game win rate against the benchmark (`eval/bench/win_rate` of `evaluate_benchmark`). Missing without `eval.benchmark` | fraction 0–1 | `pbt.bench_episodes` benchmark games | `agents/ppo/selfplay/pbt.py:218`–`221` |
| `pbt/p{i}/ts_mu`, `pbt/p{i}/ts_sigma` | TrueSkill of member *i* from this step's round robin: every ordered pair of main members (a against b's ghosts, `head_to_head`), each game scored 1 / 0.5 (cut off at the round limit) / 0. A fresh rating every step | TrueSkill points (start 25, 25/3) | `pbt.h2h_episodes` games per ordered pair | `agents/ppo/selfplay/pbt.py:206`–`213` |
| `pbt/p{i}/ts_conservative` | `ts_mu − 3 · ts_sigma` | TrueSkill points | as above | `agents/ppo/selfplay/pbt.py:223` |
| `pbt/p{i}/fitness` | main members: `bench_win_rate + trueskill_weight · ts_conservative / 50` (no benchmark: the TrueSkill term alone). The exploiter: `vs_leader_win_rate`. The bottom `truncation` share of main members by this value is replaced | dimensionless | as above | `agents/ppo/selfplay/pbt.py:180` |
| `pbt/p{i}/vs_leader_win_rate` | exploiter only: its game win rate against the leader's ghosts | fraction 0–1 | `pbt.h2h_episodes` games | `agents/ppo/selfplay/pbt.py:228`–`230` |
| `pbt/p{i}/<gene>` | member *i*'s gene after the step (`lr`, `entropy_coef`, `clip_eps`, `gae_lambda`, `ghost_history_prob`, as listed in `pbt.genes`) | the gene's | (a value) | `agents/ppo/train.py:489` |
| `pbt/p{i}/parent` | the member whose weights *i* last copied; −1 if it never copied any | member id | (a value) | `agents/ppo/train.py:490` |
| `pbt/leader` | the main member with the highest fitness (ties: the lower id). The exploiter trains against its ghosts until the next step | member id | (a value) | `agents/ppo/train.py:482` |
| `pbt/exploits` | members replaced at this step | count | (a count) | `agents/ppo/train.py:483` |

`train/p{i}/*` and `loss/p{i}/*` keep their meaning: policy *i* is member *i*. After an exploit,
member *i* plays with the donor's weights, so its curves jump.

## `distill/*`: distillation and behaviour cloning

Logged by `python -m agents.ppo.distill` ([analysis.md](analysis.md#a-new-architecture-distillation),
[training.md](training.md#behaviour-cloning-warm-start)), once per iteration, not by training runs. `ce`,
`kl`, `value_mse` and `agree` are the mean over every minibatch of the iteration's `--n-epochs` epochs,
each measured just before its optimizer step. An iteration's states are `--n-envs` × `--n-steps`.

| Key | Definition | Unit | Teacher | `file:line` |
|---|---|---|---|---|
| `distill/kl` | KL(teacher ‖ student) over the legal actions | nats | checkpoint | `agents/ppo/analysis/distill.py:81` |
| `distill/ce` | cross-entropy of the student's masked policy to the bot's action, `-mean(log π(a_bot∣s))` | nats | bot | `agents/ppo/analysis/cloning.py:118` |
| `distill/value_mse` | checkpoint: mean squared gap between the student's and the teacher's V(s). Bot: between V(s) and the discounted return, on random samples from the bot's finished games; missing until one has finished | reward² | both | `agents/ppo/analysis/distill.py:82`, `agents/ppo/analysis/cloning.py:123` |
| `distill/agree` | share of states where the student's most likely action is the teacher's (checkpoint: its most likely one; bot: the one it would play) | fraction 0–1 | both | `agents/ppo/analysis/distill.py:83`, `agents/ppo/analysis/cloning.py:119` |
| `distill/beta` | the chance this iteration that a step (checkpoint) or a game that starts now (bot) is the teacher's | fraction 0–1 | both | `agents/ppo/analysis/distill.py:210` |
| `distill/teacher_share` | share of the iteration's env steps the bot really played. It lags beta, because a game keeps its player | fraction 0–1 | bot | `agents/ppo/analysis/distill.py:212` |
| `distill/value_samples` | (state, return) pairs held for the value loss, at most 20,000 (`VALUE_BUFFER`) | count | bot | `agents/ppo/analysis/distill.py:213` |
| `eval/teacher_battle_win_rate` | the teacher's `eval/battle_win_rate` on the student's eval games, logged once, at iteration 0 | fraction 0–1 | both | `agents/ppo/analysis/distill.py:182` |

The student's `eval/*` keys have the definitions above. With `--ghosts-from` the opponents are those ghosts
instead of random teams.

## `exit/*`: expert iteration

Logged by `python -m agents.ppo.expert` ([training.md](training.md#expert-iteration)), once per iteration. Both
players play the same `--search-episodes` (50) games: the seeds and opponents of `eval/bench/*` with a benchmark, else
those of `eval/*`. *Policy* is the raw network, *search* the turn search guided by that same network.

| Key | Definition | Unit | `file:line` |
|---|---|---|---|
| `exit/policy_win_rate`, `exit/search_win_rate` | games won / games | fraction 0–1 | `agents/ppo/analysis/expert.py:164` |
| `exit/policy_battle_win_rate`, `exit/search_battle_win_rate` | battles won / battles fought, over all the games | fraction 0–1 | `agents/ppo/analysis/expert.py:164` |
| `exit/gap` | `exit/search_battle_win_rate − exit/policy_battle_win_rate`. The run stops once it has been below `--tolerance` for `--patience` iterations in a row (`gap_closed`, `agents/ppo/analysis/expert.py:105`). Negative: the policy does better without searching | fraction | `agents/ppo/analysis/expert.py:166` |
| `exit/game_gap` | the same difference in games won. It reaches 0 as soon as both win every game, so it doesn't stop the run | fraction | `agents/ppo/analysis/expert.py:167` |
| `exit/value_weight` | the weight on the value head in this iteration's search evaluation, and for labelling in the next iteration: 0 until `--value-warmup` value samples were held once, then `--value-weight` | weight | `agents/ppo/analysis/expert.py:252` |

The run also logs these, with the definitions above:
- `distill/ce`, `distill/agree`, `distill/value_mse`, `distill/teacher_share` and `distill/value_samples`, where the
  bot is the guided search; `distill/beta` is constant.
- `eval/*` and, with `--benchmark`, `eval/bench/*` of the raw policy over `--eval-episodes` games, after every
  iteration.
- `perf/sps`: env steps labelled per second. Here it covers only the playing and labelling, not the training or
  the evaluations (`agents/ppo/analysis/expert.py:244`).

## Ratings league

The league ranks checkpoints and scripted bots against each other. It is not logged during
training: it is written by `python -m agents.ppo.league` to `runs/league/` (or `--dir`), see
[commands.md](commands.md#8-reuse-data-for-training).

**A match is one game.** Player A plays B's ghosts through `head_to_head`
(`agents/ppo/evaluation/evaluate.py:226`):
- B first plays `games` games of its own on seeds `15000 + i` (`h2h_ghosts`,
  `agents/ppo/evaluation/evaluate.py:213`).
- A then plays `games` games on seeds `10000 + i` against those teams.
- Every pairing is played in both directions (`League.play_pairing`, `agents/ppo/evaluation/league.py:233`),
  which cancels the advantage of whichever side plays rather than being ghosted.
- A game scores 1 if A won it, 0.5 if it was cut off at the round limit, and 0 if A lost
  (`game_outcome`, `agents/ppo/evaluation/league.py:49`).
- Each game is one row of `matches.jsonl`. The row holds the score, the wins, losses and draws, the
  rounds, every battle's round and outcome, and the engine stamp (`agents/ppo/evaluation/league.py:213`).

**Scheduling is Swiss-style** (`League.play`, `agents/ppo/evaluation/league.py:250`):
- Each player not yet scheduled meets the anchors plus the `--neighbours` (default 6) players
  nearest its current rating (`agents/ppo/evaluation/league.py:243`). Players without games sit at the
  anchors' mean.
- A pairing that has already been played is not replayed.

### `ratings.csv`

| Column | Definition | Unit | `file:line` |
|---|---|---|---|
| `elo` | Bradley–Terry rating: P(A beats B) = 1 / (1 + 10^((r_B − r_A)/400)). Maximum likelihood over every game, a draw counted as half a win, anchors held fixed. The CLI adds a weak Gaussian prior (sd `--prior-sd` = 1000 Elo, centred on the anchors) so that perfect records stay finite; `--prior-sd 0` is pure MLE | Elo points | `agents/ppo/evaluation/ratings.py:62`, `agents/ppo/evaluation/league.py:45` |
| `ci_low`, `ci_high` | 95% percentile bootstrap interval: resample the games with replacement (`--bootstrap` = 200 times) and refit. Empty if fewer than half of the resamples rated the player | Elo points | `agents/ppo/evaluation/ratings.py:157` |
| `games`, `score` | games played (either side) and the mean score over them | games, fraction 0–1 | `agents/ppo/evaluation/league.py:272` |
| `ts_mu`, `ts_sigma` | TrueSkill (two players, with draws; mu 25, sigma 25/3, draw probability 0.10), replayed over `matches.jsonl` in file order. It is online, so the order of the games matters | TrueSkill points | `agents/ppo/evaluation/ratings.py:193` |
| `ts_conservative` | `ts_mu − 3 ts_sigma`: a lower bound on skill, the value to rank by when sigma differs | TrueSkill points | `agents/ppo/evaluation/ratings.py:211` |

`winrate_matrix.csv` gives, for each pair, the row player's mean score against the column player,
over both directions (`score_table`, `agents/ppo/evaluation/ratings.py:251`). Cells for pairs that never met
are empty.

How to read the ratings:
- **Ratings are relative.** Only differences mean anything: 200 Elo points ≈ a 76% expected score.
  The scale is pinned by the anchor, the scripted `greedy` bot at **1000**. The bot's own rating
  never moves.
- **They are valid within one engine version.** `league.json` and every row of `matches.jsonl`
  carry the engine stamp, and the league refuses to load anything from another version or
  fingerprint, with no override (`agents/ppo/evaluation/league.py:85`). After an `ENGINE_VERSION` bump, start
  a new `--dir`.
- **Read them with the win-rate matrix.** Bradley–Terry assumes strength is transitive (A beats B
  and B beats C ⇒ A beats C). Teams in this game can counter each other (rock–paper–scissors), so
  one number per player can hide a counter. Check the matrix before you conclude that a
  higher-rated player beats a given lower-rated one.
- **Checkpoints are pinned.** A player is the checkpoint file as it was at `add` (by sha256), so
  if `best.pt` changes, `play` refuses it. Add the new file under a new id.

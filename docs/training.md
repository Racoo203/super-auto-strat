# Training the PPO agent

[← Documentation home](../README.md#documentation)

`agents/ppo/` is a from-scratch PPO; [notebooks/PPO.ipynb](../notebooks/PPO.ipynb) walks through the code. This page
covers running it: from Python, from the `run.py` CLI, what a run writes, resuming, and inspecting
how the agent plays. For the server see [deploy/README.md](../deploy/README.md). For hyperparameter
search see [tuning.md](tuning.md).

## Configuration

A run's settings are an `ExperimentConfig` (`agents/ppo/config.py`) of seven groups. Every field
has a comment there.

| Group | Class | Holds |
|---|---|---|
| `run` | `RunConfig` | seed, `n_updates`, `n_envs`, network (`arch`, `hidden`, `shared_trunk`, `init_from`; [below](#networks)), checkpoints, `runs_dir`, `log_rollouts_every` |
| `ppo` | `PPOParams` | the hyperparameters of the update: `algo` (`ppo`, or the baselines `reinforce` and `a2c`, [below](#is-ppo-worth-it-the-policy-gradient-baselines)), `n_steps`, `gamma_mode` (`round`: discount once per round, the default; `step`: once per env step), `gamma`, `gae_lambda`, `lr`, `n_epochs`, `minibatch_size`, `clip_eps`, `max_grad_norm`, `value_coef`, `entropy_coef`, `normalize_advantage`, and the KL penalty to a warm start's teacher: `bc_kl_coef` (0 = off), `bc_kl_updates` ([below](#behaviour-cloning-warm-start)) |
| `selfplay` | `SelfPlayConfig` | opponents: `opponent`, `n_policies`, `opponents`, ghost pool sizes and probabilities, `ghosts_from`, and how a ghost is picked: `sampling` (`uniform` or `pfsp`), `pfsp_power`, `pfsp_ema` (below) |
| `eval` | `EvalConfig` | `every`, `episodes`, `benchmark`, `objective` (which benchmark score ranks the run), `benchmark_only`, `greedy` |
| `env` | `EnvConfig` | `SapEnv` arguments for training and every evaluation: `win_reward`, `loss_reward`, `draw_reward`, `invalid_action_penalty`, `max_shop_actions`, `max_rounds` |
| `pbt` | `PBTConfig` | population-based training, off by default: `enabled`, `population`, `interval`, `truncation`, `perturb_factors`, `genes`, `bounds`, `bench_episodes`, `h2h_episodes`, `trueskill_weight`, `exploiter` ([below](#population-based-training)) |
| `dqn` | `DQNConfig` | the DQN baseline's hyperparameters, read only by `python -m agents.dqn.run` ([below](#the-masked-dqn-baseline)): `n_step`, `buffer_size`, `learning_starts`, `lr`, `batch_size`, `train_every`, `target_update_every`, `max_grad_norm`, `epsilon_start`, `epsilon_end`, `epsilon_decay_steps` |

Experiments are YAML files under `configs/`, loaded with OmegaConf (not Hydra):

```yaml
# configs/experiments/baseline-selfplay.yaml
defaults:
  - ../base.yaml        # shared settings: the benchmark
run:
  n_updates: 5000
selfplay:
  opponent: ghosts
```

**Precedence**, lowest to highest: the dataclass defaults, the files in the YAML's `defaults:` list
(paths relative to that file, in order, recursively), the experiment file itself, `--from-trial`,
then `group.key=value` overrides on the command line. So `--from-trial ppo-tune:7 ppo.lr=1e-4` uses
trial 7's params, except `lr`. A key that doesn't exist is an error, and an old flat name gets a hint
(`lr` → `ppo.lr`). Paths inside values (`eval.benchmark`, `run.init_from`, `selfplay.ghosts_from`)
are relative to the working directory, not to the YAML file.

| File | What |
|---|---|
| `configs/base.yaml` | settings every experiment shares (`eval.benchmark: benchmarks/bench-v1.jsonl`) |
| `configs/experiments/baseline-selfplay.yaml` | the server's default long run: shared-policy self-play, 5000 updates |
| `configs/experiments/reinforce.yaml`, `a2c.yaml` | the same run with a vanilla policy gradient instead of PPO ([below](#is-ppo-worth-it-the-policy-gradient-baselines)) |
| `configs/experiments/bc-finetune.yaml` | the same run from a behaviour-cloned start, with the KL penalty ([below](#behaviour-cloning-warm-start)) |
| `configs/experiments/dqn.yaml` | the same run with a masked n-step double DQN, for `python -m agents.dqn.run` ([below](#the-masked-dqn-baseline)) |
| `configs/tune/ppo-core.yaml` | the tuning trials' fixed settings and search space ([tuning.md](tuning.md)) |
| `configs/sweeps/capacity.yaml` | the network-size sweep: 8 networks × 3 seeds ([below](#sweeps)) |
| `configs/sweeps/entity.yaml` | the entity network against those 8, same settings and seeds ([below](#sweeps)) |
| `configs/pbt/pbt-4.yaml` | population-based training with four members ([below](#population-based-training)) |

### Networks

| Setting | What |
|---|---|
| `run.arch=mlp` (default) | ReLU MLP; `run.hidden` lists its layer sizes |
| `run.arch=simba` | SimBa (Lee et al., ICLR 2025): running observation normalisation, then residual blocks with LayerNorm. `run.hidden` is the width once per block: `'run.hidden=[256,256]'` is width 256 with 2 blocks. Unequal sizes are an error, so always set `run.hidden` with it |
| `run.arch=entity` | a transformer over the pets and items: one token per team, shop pet and shop item slot plus one for the globals, and each action's logit read off the slots it names ([ADR 0006](decisions/0006-entity-encoder.md)). `run.hidden` is the width once per transformer layer: `'run.hidden=[128,128]'` is width 128 with 2 layers. Unequal sizes, or a width not divisible by its 4 heads, are an error, so always set `run.hidden` with it |
| `run.arch=dueling` | the Q-network of the DQN baseline: the `mlp` trunk with a value head and an advantage head ([below](#the-masked-dqn-baseline)). `agents.ppo.run` and `distill` refuse to train it |
| `run.shared_trunk=false` | the value head gets its own trunk of the same sizes (about twice the parameters), so the value loss no longer shapes the policy's features |

SimBa's observation statistics are part of the checkpoint. They only change after each PPO update,
never during a rollout or between minibatches: PPO compares new and old log-probs on the same states,
so both must see the same inputs.

## Sweeps

`python -m agents.ppo.sweep` trains a fixed list of variants with several seeds, one run after
another. (`make tune` samples parameters; a sweep runs exactly what its file lists.) The file holds
every run's shared settings plus a `sweep:` section:

```yaml
defaults: [../experiments/baseline-selfplay.yaml]
run: {n_updates: 1000}
sweep:
  seeds: [1, 2, 3]
  variants:
    mlp-256-256: {run: {arch: mlp, hidden: [256, 256]}}
    simba-256x2: {run: {arch: simba, hidden: [256, 256]}}
```

```
python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml --dry-run
python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml
python scripts/capacity_report.py --config configs/sweeps/capacity.yaml
```

- Runs are named `<file>-<variant>-s<seed>` and tracked in the Optuna study `ppo-sweep`.
- Rerun the same command to continue: finished runs are skipped, interrupted ones resume, crashed
  ones are retried. Changed settings are refused, except a higher `run.n_updates`.
- `--only VARIANT ...` and `--seeds N ...` pick a subset. Put `key=value` overrides before them.
- A key that a variant sets can't be overridden.

**The capacity sweep** asks whether the default network is the right size: MLPs from (256, 256) to
the default (2048, 1024, 512), and SimBa at width 256 and 512 with 2 and 4 blocks. Each of the 24
runs takes about 1M env steps. `scripts/capacity_report.py` writes `runs/capacity-report/`:
benchmark win rate against parameters and against training time, the `diag/*` curves, and
`summary.csv`. It lists unfinished runs and leaves them out (`--partial` includes them). How to read
the result: [metrics.md](metrics.md#reading-them-too-small-too-big-or-losing-plasticity).

Results: pending. The sweep has not been run yet.

**The entity sweep**, `configs/sweeps/entity.yaml`, adds the entity network (width 128, 2 layers) to the
same eight networks, at the same env steps and seeds. Its runs are separate from the capacity sweep's, so
once that one has picked a size, train just the two that matter:

```
python -m agents.ppo.sweep --config configs/sweeps/entity.yaml --only entity-128x2 <best variant>
python scripts/capacity_report.py --config configs/sweeps/entity.yaml --only entity-128x2 <best variant>
```

The report goes to `runs/entity-report/`. Compare the win rates at equal env steps, and look at the training
time too: the entity network has fewer parameters but costs more per step. The rule for making it the
default is in [ADR 0006](decisions/0006-entity-encoder.md#comparison-pending).

Results: pending. The comparison has not been run yet.

## From Python

```python
from agents.ppo import ExperimentConfig, train
from agents.ppo.config import load_config

cfg = ExperimentConfig.from_flat  # build from the flat field names, e.g. n_updates, lr
result = train(cfg(n_updates=300), "baseline")                       # tracked run -> runs/baseline/
train(cfg(n_updates=300, n_policies=2), "duel")                     # two agents trained against each other
train(cfg(n_updates=300, opponent="random"), "random")              # the original: random opponent teams
train(cfg(benchmark="benchmarks/bench-v1.jsonl"), "bench")          # objective: games won vs the benchmark
train(load_config("configs/experiments/baseline-selfplay.yaml", ["run.n_updates=300"]), "yaml")
result.best_objective   # best objective seen (the Optuna value): eval/bench/win_rate with a
                        # benchmark, else eval/battle_win_rate (with a warning)
```

`from_flat` takes the field names of the old flat `PPOConfig` (`config.FLAT_KEYS` maps each one to
its group), and `cfg.with_flat(lr=1e-4)` returns a changed copy. Opponents are **ghosts** by default.
This is self-play as in Super Auto Pets: each player fights a snapshot of a team another player
built at the same round ([architecture.md](architecture.md#self-play-with-ghosts)).

**Prioritised opponents (PFSP).** `selfplay.sampling=pfsp` makes each policy meet the ghost sources
it beats least more often: within the chosen group, a source is weighted by
`(1 − win rate)^pfsp_power`, with the win rate a running average per policy, source and round
bucket ([architecture.md](architecture.md#self-play-with-ghosts)). A source is another policy (or
all frozen imports), so it needs `n_policies > 1`:

```
python -m agents.ppo.run --config $E --name pfsp selfplay.n_policies=4 selfplay.sampling=pfsp
```

| Key | What | Default |
|---|---|---|
| `selfplay.sampling` | `uniform`: any matching ghost; `pfsp`: by source, weighted by win rate | uniform |
| `selfplay.pfsp_power` | p in `(1 − w)^p`: higher focuses harder on the hardest sources; 0 = equal per source | 2.0 |
| `selfplay.pfsp_ema` | step of the running win rate per battle (`w += pfsp_ema × (score − w)`) | 0.05 |

Watch `ghosts/pfsp_entropy` ([metrics.md](metrics.md#ghosts-the-self-play-pool)): if it falls
toward 0, the policies only meet one opponent.

Async envs spawn subprocesses, so on Windows scripts need an `if __name__ == "__main__":` guard.
Use `run.py` (below) rather than a notebook for anything long.

## `run.py`: one long, resumable run

```
E=configs/experiments/baseline-selfplay.yaml
python -m agents.ppo.run --config $E --name final
python -m agents.ppo.run --config $E --name final --resume                 # after a crash/interrupt
python -m agents.ppo.run --config $E --name final --from-trial ppo-tune:7  # tuned hyperparameters
python -m agents.ppo.run --config $E --name final ppo.lr=1e-4 run.n_updates=8000
python -m agents.ppo.run --config $E --print-config                        # the resolved config, as YAML
python -m agents.ppo.run --help
```

| Argument | What | Default |
|---|---|---|
| `--config YAML` | the experiment file | none: the dataclass defaults |
| `group.key=value` | overrides, any number, e.g. `ppo.lr=1e-4 'run.hidden=[512,256]'` | – |
| `--name` | run directory `runs/<name>/` | a timestamp |
| `--resume` | continue `runs/<name>/checkpoints/latest*.pt`; refuses a changed config (below) | off |
| `--force` | with `--resume`: continue even though the config changed | off |
| `--from-trial STUDY:N` | the tuned params of Optuna trial N: the names in its `tuned_params` attr (older trials: `lr, entropy_coef, clip_eps, gae_lambda, n_epochs`). The trial's own `n_updates`, `n_envs`, etc. are not copied | – |
| `--storage` | Optuna storage `--from-trial` reads | `sqlite:///<run.runs_dir>/optuna.db` |
| `--allow-engine-mismatch` | same as `run.allow_engine_mismatch=true`: load checkpoints and ghost pools saved by a different engine version (`--resume`, `run.init_from`, `selfplay.ghosts_from`) with a warning instead of an error ([architecture.md](architecture.md#engine-version)) | off |
| `--print-config` | print the resolved config and exit | off |

With `run.init_from` set, `run.arch`, `run.hidden` and `run.shared_trunk` come from that checkpoint unless a file or an
override sets them. `run.init_from` is ignored when `--resume` finds a checkpoint.

### The old flags

`run.py` had one flag per field before configs moved to YAML. Each now names its key and refuses to
run (`--updates is gone: ... Use run.n_updates=<value>`).

| Old flag | Key now | Default |
|---|---|---|
| `--updates` | `run.n_updates` | 1000 |
| `--lr` | `ppo.lr` | 2.5e-4 |
| `--entropy-coef` | `ppo.entropy_coef` | 0.01 |
| `--clip-eps` | `ppo.clip_eps` | 0.2 |
| `--gae-lambda` | `ppo.gae_lambda` | 0.95 |
| `--n-epochs` | `ppo.n_epochs` | 4 |
| `--n-envs` | `run.n_envs` (env worker processes, ~ physical cores) | 8 |
| `--n-policies` | `selfplay.n_policies` (P > 1: P agents trained against each other) | 1 |
| `--opponent` | `selfplay.opponent`: `ghosts` (self-play) or `random` | ghosts |
| `--seed` | `run.seed` | 0 |
| `--eval-every` | `eval.every` (updates between evaluations, 0 = never) | 25 |
| `--eval-episodes` | `eval.episodes` (games per evaluation, for each opponent kind) | 200 |
| `--benchmark FILE` | `eval.benchmark`: a benchmark file ([benchmarks/README.md](../benchmarks/README.md)). Policy 0 plays `eval.episodes` games against it at each eval, and its game win rate `eval/bench/win_rate` becomes the objective. A benchmark from another engine is always refused | empty (old objective, with a warning); `configs/base.yaml` sets `benchmarks/bench-v1.jsonl` |
| `--checkpoint-every` | `run.checkpoint_every` | 50 |
| `--keep-checkpoints` | `run.keep_checkpoints` (numbered checkpoints kept, 0 = all) | 3 |
| `--runs-dir` | `run.runs_dir` | runs |
| `--hidden N [N ...]` | `run.hidden`, a list: `'run.hidden=[512,256]'` | [2048, 1024, 512], or the `run.init_from` checkpoint's |
| `--arch` | `run.arch` (`network.ARCHS` key: `mlp`, `simba`, `entity`; `dueling` is DQN's) | mlp |
| `--init-from CKPT` | `run.init_from`: start every policy from these weights (fresh optimizer, update 0) | – |
| `--ghosts-from RUN\|FILE` (repeatable) | `selfplay.ghosts_from`, a list: `'selfplay.ghosts_from=[runs/a,runs/b]'`. Saved ghost pools loaded as frozen opponents | [] |
| `--ghost-frozen-prob` | `selfplay.ghost_frozen_prob`: chance an opponent is one of those frozen ghosts | 0.2 |
| `--log-rollouts-every K` | `run.log_rollouts_every`: keep every K-th rollout as `rollouts/update_XXXX.npz` (0 = never) | 0 |
| `--params-json JSON\|FILE` | a YAML file passed as `--config` (it can list another under `defaults:`) | – |

`--name`, `--resume`, `--from-trial`, `--storage` and `--allow-engine-mismatch` are unchanged.

**Evaluation cost.** Each evaluation plays `eval.episodes` games against random teams. With a
benchmark it plays `eval.episodes` more against it, and with ghosts `eval.episodes`
more against the live ghost pool. So a self-play eval with a benchmark and the default of 200 plays
600 games. `eval.benchmark_only=true` plays only the benchmark games, as tuning does
([ADR 0007](decisions/0007-tuning-objective.md)). An untrained network takes about 0.3–0.4 s per game on a laptop CPU, and trained agents
survive more rounds, so expect an eval to take a few minutes. If that is too slow, use
`eval.every=50`. Lowering `eval.episodes` makes the objective noisier: at a win rate of 0.5,
200 games give a standard error of about 0.035. Eval games vs random teams use fixed seeds
(`seed + 10000 + i`), so evaluations of one run are comparable over time. Benchmark games use the
same seeds (`10000 + i`) for every run, so runs are comparable with each other too.

## What a run writes

```
runs/
  optuna.db                     every run is a trial (study "ppo"); tuning uses "ppo-tune"
  <run>/
    config.yaml                 the resolved ExperimentConfig (runs from before YAML configs: config.json)
    metrics.jsonl               one JSON line per update
    tb/                         TensorBoard event files
    replays/update_XXXX.jsonl   the evaluation games vs random teams, every decision + frame recorded
    replays/vs_ghosts/          the same evals vs the live ghost pool (no frames)
    replays/vs_imported/        ... vs the frozen selfplay.ghosts_from ghosts, when there are any
    replays/h2h_p0_vs_p1/       ... policy 0 vs policy 1's ghosts, with n_policies > 1
    ghosts/latest.jsonl         the self-play ghost pool (each eval + on exit; restored by --resume)
    ghosts/update_XXXX.jsonl    a snapshot of the pool at each eval
    ghosts/pfsp.json            PFSP win rates per (policy, source, round bucket), saved with latest.jsonl
    rollouts/update_XXXX.npz    with run.log_rollouts_every: raw PPO rollouts (agents/ppo/analysis/datasets.py)
    pbt.jsonl                   with pbt.enabled: one line per PBT step (fitness, leader, exploits, genes, lineage)
    report.html                 written by `python -m agents.ppo.report runs/<run>`
    checkpoints/
      latest.pt                 newest weights + optimizer (each eval and on exit)
      best.pt                   weights at the best objective so far (eval/bench/win_rate, or eval/battle_win_rate)
      update_XXXX.pt            every checkpoint_every updates, newest keep_checkpoints kept
      latest_p1.pt, best_p1.pt  the other policies, with n_policies > 1
```

Logged metrics are listed in the `agents/ppo/train.py` docstring. Which ones to read is covered in
[monitoring.md](monitoring.md).

## Resume semantics

- `--resume` loads each policy's `latest.pt` (model, optimizer, update counter) and continues at
  the next update. With no checkpoint it starts fresh. Once the run has reached `run.n_updates` it
  exits at once with "nothing to do". That is why the server always passes `--resume`.
- `latest.pt` records the last update whose PPO step **finished**. An update cut off mid-rollout
  (Ctrl+C, SIGTERM, a crash) is redone on resume, not skipped.
- `latest.pt` is written at every evaluation and on exit. After a hard kill (power cut, OOM-kill)
  you lose up to `eval.every` updates.
- The self-play ghost pool is restored from `ghosts/latest.jsonl` ("restored N ghosts" in the log),
  frozen `selfplay.ghosts_from` imports included, so they aren't imported twice. After a hard kill it is
  the pool of the last eval. Runs from before pools were saved rebuild theirs within a few updates.
  The PFSP win rates are restored from `ghosts/pfsp.json` the same way (runs without one start
  every rate at 0.5).
- With PBT, each `latest*.pt` also holds its member (genes, lineage, last fitness) and the
  leader, and `--resume` restores them and puts each member's `lr` back into its optimizer. The
  PBT step saves every `latest*.pt` right after it, so weights and genes always match. Its random
  choices are seeded by `(run.seed, update)`, so a resumed run makes the same ones.
- Not persisted: the RNG state.
- Writes append to the same `runs/<name>/` directory. Each launch opens a **new** Optuna trial,
  because Optuna can't resume a trial. One long run with restarts shows up as several trials.
- The config (`--config`, `--from-trial`, overrides) is re-read on every launch. `--resume`
  compares it with the run's saved `config.yaml` and refuses to continue if anything changed, listing
  each difference (`ppo.lr: 0.00025 -> 0.001`). Two keys may change: `run.n_updates` (to extend a
  run) and `run.allow_engine_mismatch`. `--force` continues anyway and saves the new config. Runs
  from before YAML configs are compared against their `config.json`. To change settings, start a new
  `--name`.
- SIGTERM (`docker stop`, `systemctl stop`) is handled like Ctrl+C: `latest.pt` is saved, the trial
  is marked FAIL and the exit code is 130, so a restart-on-failure supervisor brings it back.
- An Optuna storage error after startup (the study deleted in the dashboard, a locked `optuna.db`)
  logs a warning and training continues. Checkpoints, metrics and TensorBoard don't depend on Optuna.

## Population-based training

PBT (Jaderberg et al. 2017) tunes hyperparameters while the run trains, instead of across
separate trials. It builds on the multi-policy setup: each policy is a **member** of a population
with its own **genes**, and the members train side by side in one run, fighting each other's ghosts
(`selfplay.opponents: others`). Why it is built this way: [ADR 0004](decisions/0004-pbt.md).

```bash
python -m agents.ppo.run --config configs/pbt/pbt-4.yaml --name pbt-4 --resume
python -m agents.ppo.run --config configs/pbt/pbt-4.yaml --name pbt-4x --resume pbt.exploiter=true
```

- **Genes** (`pbt.genes`): `lr`, `entropy_coef`, `clip_eps`, `gae_lambda` (each member's own
  `PPOParams`; `lr` sits in its optimizer) and `selfplay.ghost_history_prob` (each member's own
  opponents). Member 0 starts from the config's values. The others start from one perturbation of
  them, so the population is diverse from update 0.
- **Every `pbt.interval` updates** (default 50), after the PPO step:
  1. **Fitness** of each main member = its game win rate against `eval.benchmark`
     (`pbt.bench_episodes` games) + `pbt.trueskill_weight × (μ − 3σ) / 50`, where μ and σ are its
     TrueSkill from a round robin among the members: every ordered pair, A against B's ghosts,
     `pbt.h2h_episodes` games each (as in the [ratings league](metrics.md#ratings-league)). The
     ratings are fresh at every step. Without a benchmark the fitness is the TrueSkill term alone,
     with a warning.
  2. **Exploit**: the bottom `pbt.truncation` share (default 0.25, at least one member) copies the
     weights, the optimizer state and the genes of a random member of the top share.
  3. **Explore**: each copied gene is multiplied by a random choice of `pbt.perturb_factors`
     (0.8 or 1.2), then clipped to `pbt.bounds`.
- **Exploiter** (`pbt.exploiter: true`): one more policy, trained only against the current
  leader's ghosts (the main member with the best fitness). Its fitness is its game win rate against
  the leader's ghosts; it is never copied over or copied from, and it re-perturbs its own genes when
  its fitness did not go up since the last step. The main members meet its ghosts like anyone else's.
- **Sizes.** PBT trains `pbt.population` (+1 exploiter) policies: leave `selfplay.n_policies` at
  1 or set it to that number. `run.n_envs` must give each policy at least one seat
  (`pbt-4.yaml`: 8 envs, two seats each).
- **Cost.** A step plays `population × bench_episodes` benchmark games, `population` ×
  `h2h_episodes` ghost-building games and `population × (population − 1) × h2h_episodes` match
  games: 1,200 games with the defaults, about as much as two regular evaluations.
- **What it writes.** One line per step in `runs/<run>/pbt.jsonl`: the update, every member's
  fitness and its parts, the leader, the exploit/explore events (old and new genes, donor), and
  every member's genes and lineage (the events that made its current weights and genes, inherited
  from the donor on exploit). The same numbers go to TensorBoard as `pbt/p{i}/*`
  ([metrics.md](metrics.md#pbt-population-based-training)).
- **Evaluation and `best.pt`** stay on policy 0. Policy 0 is a member like the others: when it
  falls to the bottom it takes a better member's weights, so it tracks the population's best.

## Is PPO worth it? The policy-gradient baselines

`ppo.algo` swaps the update rule and nothing else. The env, the opponents, the network, the value
loss, the entropy bonus, advantage normalisation, gradient clipping and evaluation stay the same, so
a difference in strength comes from PPO's clipping, epochs and minibatches.

| `ppo.algo` | Policy loss | Advantages | Gradient steps per update (default sizes) |
|---|---|---|---|
| `ppo` (default) | clipped surrogate | GAE(`gae_lambda`) | 16 (4 epochs × 4 minibatches) |
| `a2c` | `-mean(log π(a∣s) · A)` | GAE(`gae_lambda`) | 1, on the whole batch |
| `reinforce` | `-mean(log π(a∣s) · A)` | Monte-Carlo return − V(s) (λ = 1) | 1, on the whole batch |

- `algo` overrides `n_epochs`, `minibatch_size` and, for `reinforce`, `gae_lambda`
  (`PPOParams.effective`, `agents/ppo/config.py`), so `ppo.algo=a2c` alone is enough. `clip_eps` is
  ignored. PBT refuses genes the algo ignores.
- `reinforce` is Monte-Carlo within the rollout: a game cut off by the end of the `n_steps` window
  still bootstraps from V(s), as in PPO.
- Env steps per update are the same for all three, `n_envs × n_steps` (1,024 by default), so equal
  `run.n_updates` means equal env steps.

**Protocol.** Three seeds per algo, at equal env steps. The numbered checkpoints are all kept, for
ratings over the course of training:

```bash
for s in 0 1 2; do for a in baseline-selfplay reinforce a2c; do
  python -m agents.ppo.run --config configs/experiments/$a.yaml --name pg-$a-s$s --resume \
    run.seed=$s run.checkpoint_every=1000 run.keep_checkpoints=0
done; done
python -m agents.ppo.league --dir runs/league-pg add runs/pg-*/checkpoints/update_*.pt bot:stacker
python -m agents.ppo.league --dir runs/league-pg play --games 50   # -> runs/league-pg/ratings.csv
```

`update_0999.pt` is 1.02M env steps, `update_4999.pt` 5.12M. Benchmark win rate against env steps,
as mean and standard deviation over seeds:

```python
import pandas as pd
from agents.ppo import load_metrics

curves = {}
for algo in ("baseline-selfplay", "reinforce", "a2c"):
    runs = [load_metrics(f"runs/pg-{algo}-s{s}")["eval/bench/win_rate"].dropna() for s in range(3)]
    seeds = pd.concat(runs, axis=1)
    seeds.index = (seeds.index + 1) * 1024  # env steps: n_envs * n_steps
    curves[algo] = seeds.agg(["mean", "std"], axis=1)
print(pd.concat(curves, axis=1))
```

**Results: pending.** The nine runs have not been done yet; they need the GPU server.

| Algo | `eval/bench/win_rate` at 1.0M / 3.1M / 5.1M env steps (3 seeds) | League rating at 1.0M / 3.1M / 5.1M |
|---|---|---|
| `ppo` | pending | pending |
| `a2c` | pending | pending |
| `reinforce` | pending | pending |

**Tune `lr` before concluding.** All three use the same `ppo.lr`, but PPO takes 16 gradient steps
where the others take one, so the baselines may simply be learning too slowly. Search each
baseline's own `lr` in its own study first, for example with
`python -m agents.ppo.tune --config configs/tune/a2c.yaml --study tune-a2c` and this file:

```yaml
# configs/tune/a2c.yaml (not in the repo)
defaults: [../experiments/a2c.yaml]
run: {n_updates: 200}
eval: {every: 20}
search:
  ppo:
    lr: {type: float, low: 1.0e-5, high: 1.0e-2, log: true}
    entropy_coef: {type: float, low: 0.0, high: 0.05}
```

## The masked DQN baseline

`agents/dqn/` is an off-policy, value-based baseline: an n-step double DQN with a dueling network. It learns
Q(s, a), the return expected after action a, from a replay buffer, instead of a policy from fresh rollouts. The
env, ghost opponents, discounting, evaluation, objective, checkpoints and tracking are PPO's own code, so
its benchmark scores and league ratings are comparable with PPO's.

**Only run it if the on-policy family stalls.** It is optional. Its condition is the comparison above,
[PPO against REINFORCE and A2C](#is-ppo-worth-it-the-policy-gradient-baselines): if those runs show the
on-policy methods stalling, their benchmark win rate flat while env steps go on, a method that reuses old data is
worth its GPU time. That comparison has not been run, so the condition is not established and no DQN run has
been done.

```bash
E=configs/experiments/dqn.yaml
python -m agents.dqn.run --config $E --name dqn-s0 --resume
python -m agents.dqn.run --config $E --name dqn-s0 --resume run.n_updates=8000   # extend it
python -m agents.dqn.run --config $E --print-config
```

It takes the arguments of [`run.py`](#runpy-one-long-resumable-run) and writes the same run directory. Its runs
go to the Optuna study `dqn`. On the server, start it from `make shell` (inside `tmux`): `make up`
always runs `agents.ppo.run`. Sweeps, tuning, validation and PBT train with PPO only.

### How it learns

| Piece | What it does | Where |
|---|---|---|
| Dueling network | Q(s, a) = V(s) + A(s, a) − mean A(s, ·), the mean over the **legal** actions only: illegal ones never get a target, so their advantages are noise | `agents/dqn/network.py` |
| Target | R + (discount) · Q_target(s′, a\*), where a\* is the online network's best **legal** action in s′ (double DQN) | `agents/dqn/losses.py` |
| n-step return | R sums up to `dqn.n_step` rewards. The bootstrap discount is the product of the steps' own γ: with `ppo.gamma_mode: round`, `ppo.gamma` on a step that ended a round and 1 on a shop action ([ADR 0005](decisions/0005-round-discount.md)) | `agents/dqn/replay.py` |
| End of a game | the window stops there and nothing is bootstrapped. A game cut off at `env.max_rounds` counts as ended, as in PPO's GAE | `agents/dqn/replay.py` |
| Replay | uniform. Prioritised replay is left out on purpose: plain DQN should show promise first | `agents/dqn/replay.py` |
| Exploration | with probability ε a uniformly random **legal** action, else the best one; ε falls linearly over env steps | `agents/dqn/explore.py` |

- **Off-policy bias.** The n-step return has no correction for exploratory or outdated actions inside the
  window, as in Rainbow. A larger `dqn.n_step` carries rewards back faster but is more biased toward what the
  replayed policy did.
- **Memory.** The replay buffer is in RAM, about 2.5 kB per transition (float16 observations, boolean
  masks, each state stored once): 0.5 GB for the default 200,000.

### How its checkpoints play

`evaluate`, the benchmark, the league, `watch` and `replay` load a DQN checkpoint like any other. They sample from
the network's action distribution by default, so a Q-network's distribution is **its greedy policy**: a softmax
of Q / 0.001 over the legal actions (`GREEDY_TEMPERATURE`). An action 0.01 below the best is already
e⁻¹⁰ times as likely, so only near-ties are drawn at random, and `--greedy` changes almost nothing. ε-greedy
play happens only in the training games. The V(s) that `watch` shows is the best legal action's Q.

PPO can't train this network, nor load its weights: the heads have different names, so the mistake is an
error rather than a policy made of Q-values. A DQN checkpoint can be a `distill` teacher.

### Settings

| Key | What | Default |
|---|---|---|
| `dqn.n_step` | rewards summed before bootstrapping | 5 |
| `dqn.buffer_size` | transitions kept, all envs together | 200,000 |
| `dqn.learning_starts` | transitions in the buffer before the first gradient step | 20,000 |
| `dqn.lr`, `dqn.batch_size` | Adam's step size, transitions per gradient step | 1e-4, 256 |
| `dqn.train_every` | env steps per gradient step: 64 gradient steps per update of 1,024 | 16 |
| `dqn.target_update_every` | gradient steps between copies of the network into the target network | 1,000 |
| `dqn.max_grad_norm` | gradient clipping; the loss is Huber, linear past an error of 1 | 10 |
| `dqn.epsilon_start`, `dqn.epsilon_end`, `dqn.epsilon_decay_steps` | ε at the start, at the end, and the env steps in between | 1, 0.05, 500,000 |

These are starting points, not tuned. Which keys of the other groups count:

| Group | Used | Refused if changed, because it would do nothing |
|---|---|---|
| `run` | all the others. `arch` must be `dueling`; `init_from` takes another DQN checkpoint | `log_rollouts_every` |
| `ppo` | `n_steps` (per env and update), `gamma`, `gamma_mode` | every other key, e.g. `ppo.lr` |
| `selfplay` | all the others. `opponents`, `pfsp_power` and `pfsp_ema` only matter with several policies or PFSP, as in PPO | `n_policies`, `sampling` |
| `eval`, `env` | all | |
| `pbt` | | `enabled` |

### Resuming

As in [Resume semantics](#resume-semantics): the network, optimizer and ghost pool come back, and so do the
target network and the step counters, so ε continues where it was. **The replay buffer is not saved.** It refills with the
resumed policy's play, and no gradient step is taken until it holds `dqn.learning_starts` transitions again
(20 updates with the defaults). A run that restarts often therefore learns less per env step.

### Protocol

Three seeds at the env steps of the PPO baseline, against the `pg-baseline-selfplay-s*` runs of the
comparison above:

```bash
for s in 0 1 2; do
  python -m agents.dqn.run --config configs/experiments/dqn.yaml --name dqn-s$s --resume \
    run.seed=$s run.checkpoint_every=1000 run.keep_checkpoints=0
done
python -m agents.ppo.league --dir runs/league-pg add runs/dqn-s*/checkpoints/update_*.pt
python -m agents.ppo.league --dir runs/league-pg play --games 50
```

The curve script [above](#is-ppo-worth-it-the-policy-gradient-baselines) works with the run names changed.

- **Env steps are matched, compute is not.** DQN takes 64 gradient steps of 256 transitions per update, PPO
  16. Compare training time (`time` in `metrics.jsonl`) as well.
- **DQN plays greedily, PPO samples.** Score PPO's final checkpoints with
  `python -m agents.ppo.benchmark eval benchmarks/bench-v1.jsonl <ckpt> --greedy` too, so that a difference
  isn't only PPO's sampling.
- **Tune before concluding.** PPO's settings have had more attention. Try at least `dqn.lr` and
  `dqn.n_step` in short runs first; `tune` can't search them.
- Watch `dqn/q` and `dqn/target` ([metrics.md](metrics.md#dqn-the-masked-dqn-baseline)). If they keep rising
  while the benchmark win rate doesn't, the network is overestimating.

**Results: pending.** Nothing has been run; it needs the GPU server, and first the condition above.

| Algo | `eval/bench/win_rate` at 1.0M / 3.1M / 5.1M env steps (3 seeds) | League rating at 1.0M / 3.1M / 5.1M |
|---|---|---|
| `dqn` | pending | pending |

## Behaviour-cloning warm start

PPO from scratch spends its first updates learning to shop at all. The scripted bots
([below](#scripted-baseline-bots)) already know how. Cloning one into a network first lets PPO start
from a policy that plays sensibly.

```bash
python -m agents.ppo.distill --teacher bot:greedy --name bc-greedy --hidden 2048 1024 512
python -m agents.ppo.run --config configs/experiments/bc-finetune.yaml --name bc-ppo --resume \
  run.init_from=runs/bc-greedy/checkpoints/best.pt
```

### Step 1: clone the bot

`distill` takes `--teacher bot:<name>` for any scripted bot, besides a checkpoint
([analysis.md](analysis.md#a-new-architecture-distillation)). A bot has no probabilities and no V(s), so
the targets are:

| Head | Target | Loss |
|---|---|---|
| policy | the action the bot would play in this state | cross-entropy on the masked logits (`distill/ce`) |
| value | the discounted return of the bot's own games from this state, with `--gamma` and `--gamma-mode` | MSE × `--value-coef` (`distill/value_mse`) |

Use the fine-tuning run's `ppo.gamma` and `ppo.gamma_mode`, or the value head starts on the wrong scale.
The defaults match.

- **DAgger, per game.** Each game is played by the bot with probability beta, else by the student. Beta
  falls from `--beta` (1) to 0 over the iterations, so the student sees the states its own mistakes lead
  to. The bot labels every state, whoever plays. (With a checkpoint teacher the draw is per step.)
- **Value targets come only from finished games that the bot played alone.** A student's game says
  nothing about what the bot's play is worth. The newest 20,000 samples are kept (`VALUE_BUFFER`), so the value head still has
  targets when beta is near 0. Until the first such game ends there are none, and `distill/value_mse` is
  missing.
- **The bot runs inside the env workers** (`BotLabels`, `agents/baselines/labels.py`), one per env, so a
  slow bot is spread over `--n-envs` processes.
- `--from-rollouts` is refused: logged rollouts hold observations, not the game a bot looks at.

Watch `distill/agree` rise and `eval/battle_win_rate` approach `eval/teacher_battle_win_rate`. One run with
`bot:greedy`, `--hidden 512 256` and the default 200 iterations (seed 0, under 6 minutes on a laptop CPU) ended
at 86% agreement. Its best eval won 0.83 of the battles against random teams, the bot itself 0.82 (50 games
each). One seed, to show that cloning works; it says nothing yet about the fine-tuning.

**`bot:search` is slow.** When it plays, one plan covers a whole turn. When the student plays and leaves
the plan, it has to plan again for the next label. So as a teacher it searches less by default:
`--beam 4 --k-ghosts 16` instead of 16 and 32. Milliseconds per label, one bot on a laptop with other jobs
running (rough figures, 49 to 150 labels each):

| Settings | The bot plays | A student that plays like `greedy` | A student that plays at random |
|---|---|---|---|
| `--beam 4 --depth 8 --k-ghosts 8` | 72 | 136 | 92 |
| `--beam 4 --k-ghosts 16` (the default for a teacher) | 136 | 240 | 140 |
| `--beam 8 --k-ghosts 16` | 130 | 333 | 172 |
| `--beam 16 --k-ghosts 32` (the default elsewhere) | 236 | 919 | not measured |

The smaller search is still far stronger than `greedy`: on the first 35 `bench-v1` games it won all 35
and 0.860 of its battles, against 0.873 for the full search
([metrics.md](metrics.md#the-turn-search-bots-scores)) and 0.666 for `greedy` (100 games).

The envs step in lockstep, so a step takes as long as its slowest worker. At a quarter of a second per label,
an iteration of 128 steps takes at least half a minute, and 200 iterations about two hours. Ways to spend less:
- fewer `--iters` or `--n-steps`, with more `--n-epochs` on each;
- a smaller search (`--beam`, `--depth`, `--k-ghosts`);
- `--budget-ms`, a limit per turn. It is not a good fit for a teacher: once the student has used up the
  turn's budget with its detours, the remaining labels of that turn are the greedy bot's.

The teacher's evaluation at the start plays `--eval-episodes` games in one process, which for `search`
takes several minutes at the default of 50.

### Step 2: fine-tune with PPO

`run.init_from` loads the clone's weights into every policy. `ppo.bc_kl_coef` adds
`c · KL(teacher ‖ policy)` over the legal actions to the loss, where the teacher is the same checkpoint,
frozen. It keeps PPO from washing the warm start out while its first advantages are still noisy.

| Key | What | Default |
|---|---|---|
| `ppo.bc_kl_coef` | the coefficient at update 0; 0 turns the penalty off, at no cost | 0 |
| `ppo.bc_kl_updates` | N: the coefficient at update *u* is `bc_kl_coef × (1 − u / N)`, and 0 from update N on | 200 |

- The penalty needs `run.init_from` and N ≥ 1; anything else is an error.
- While it is on, each minibatch costs one more forward pass, through the teacher. At update N the
  teacher is dropped.
- With several policies or PBT, every policy is held to the same teacher with the same coefficient.
- `--resume` loads the teacher from `run.init_from` again and continues the decay at the right update, so
  keep that file until update N. After N it is no longer read.
- Watch `loss/bc_kl`: how far the policy has moved from the clone ([metrics.md](metrics.md#loss-ppo-update-diagnostics)).

`configs/experiments/bc-finetune.yaml` is `baseline-selfplay.yaml` plus the warm start and the penalty
(0.2 over 200 updates, a starting point that has not been tuned).

### Does it help? The comparison with PPO from scratch

The question is how many env steps each arm needs to reach the greedy bot's game win rate on the
benchmark, 0.765 on `bench-v1` ([benchmarks/README.md](../benchmarks/README.md#reference-scores)).
Three arms, three seeds, same network and settings; each seed clones its own student:

```bash
E=configs/experiments
for s in 0 1 2; do
  python -m agents.ppo.distill --teacher bot:greedy --name bc-greedy-s$s --seed $s --hidden 2048 1024 512
  I=run.init_from=runs/bc-greedy-s$s/checkpoints/best.pt
  python -m agents.ppo.run --config $E/baseline-selfplay.yaml --name bcvs-scratch-s$s --resume run.seed=$s
  python -m agents.ppo.run --config $E/bc-finetune.yaml --name bcvs-kl-s$s --resume run.seed=$s $I
  python -m agents.ppo.run --config $E/bc-finetune.yaml --name bcvs-nokl-s$s --resume run.seed=$s $I ppo.bc_kl_coef=0
done
```

`nokl` is the warm start without the penalty, to see what the penalty adds.

```python
from agents.ppo import load_metrics

TARGET, STEPS = 0.765, 1024               # greedy on bench-v1; env steps per update (n_envs * n_steps)
CLONING = {"scratch": 0, "kl": 200 * 1024, "nokl": 200 * 1024}   # distill: iters * n_envs * n_steps
for arm, cloning in CLONING.items():
    for s in range(3):
        wins = load_metrics(f"runs/bcvs-{arm}-s{s}")["eval/bench/win_rate"].dropna()
        reached = wins.index[(wins >= TARGET) & (wins.shift(-1) >= TARGET)]   # two evals in a row
        steps = (reached[0] + 1) * STEPS if len(reached) else None
        print(arm, s, "never" if steps is None else f"{steps:,} PPO steps, {steps + cloning:,} with cloning")
```

- **Two evals in a row** must reach the target: one eval of 200 games has a standard error of 0.03.
- **Report both counts.** Cloning uses env steps too (205k with the defaults), plus the bot's time.
- The first eval is at update 24 (25,600 env steps), so a clone that starts near the target shows up there.
  Score the clone itself with
  `python -m agents.ppo.benchmark eval benchmarks/bench-v1.jsonl runs/bc-greedy-s0/checkpoints/best.pt`.
- Compare the final `eval/bench/win_rate` as well. A warm start that gets there sooner but levels off
  lower has copied the bot's limits.

**Results: pending.** The runs have not been done yet; they need the GPU server.

| Arm | Env steps to 0.765 (3 seeds), PPO only / with cloning | Final `eval/bench/win_rate` |
|---|---|---|
| `scratch` | pending | pending |
| `kl` | pending | pending |
| `nokl` | pending | pending |

## Expert iteration

`python -m agents.ppo.expert` lets a network learn from its own search, as AlphaZero does, but without a
full game tree. The expert is the [turn-search bot](#the-turn-search-bot) guided by the current network. The network
learns to play the search's actions directly; the better network then guides a better search; repeat.

**Only run it once the search bot clearly beats PPO in the league.** If it doesn't, searching a turn is not worth
much over the policy, and there is little to learn from it. That has not been checked yet, so no run has been done:

```bash
python -m agents.ppo.league --dir runs/league-exit add runs/final/checkpoints/best.pt bot:search
python -m agents.ppo.league --dir runs/league-exit play --games 50
```

"Clearly" means that in `runs/league-exit/ratings.csv` the `ci_low` of `bot:search` is above the `ci_high` of the best
PPO checkpoint (here the run `final`). If the intervals overlap, play more games (a new `--dir` with a larger `--games`).

```bash
python -m agents.ppo.distill --teacher bot:search --name bc-search --hidden 2048 1024 512     # optional start
python -m agents.ppo.expert --init-from runs/bc-search/checkpoints/best.pt --name exit --resume \
  --benchmark benchmarks/bench-v1.jsonl --ghosts scout.jsonl --ghosts-from runs/final
python -m agents.ppo.expert --name exit-scratch --hidden 512 256 --benchmark benchmarks/bench-v1.jsonl   # from scratch
```

`--init-from` takes any policy checkpoint and its network sizes. Without it the network starts untrained.
Two flags look alike: `--ghosts` is the pool the *search* scores its plans against, `--ghosts-from` the
opponents of the training games (default: random teams). The default `--ghosts` is `bench-v1`. When that is also the
benchmark, the search sees the test, so build a separate `scout.jsonl`
([metrics.md](metrics.md#the-turn-search-bots-scores)).

### One iteration

1. **Label.** Play `--n-steps` steps in each of `--n-envs` envs. The guided search labels every state with the
   action it would play. With probability `--beta` (0.5) a game is played by the search, else by the policy, so
   the labels also cover the states the policy's own mistakes lead to.
2. **Train** with the code of [cloning](#step-1-clone-the-bot): cross-entropy of the policy to the labels, MSE of the
   value head to discounted returns.
3. **Update the expert.** The env workers get the new weights and label their current states again.
4. **Evaluate** the raw policy and the search guided by the same policy on the same seeds, against `--benchmark`
   (else random teams). Both win rates and the gap are logged as `exit/*`
   ([metrics.md](metrics.md#exit-expert-iteration)).
5. **Stop** when the gap in battles won has been below `--tolerance` (0.02) for `--patience` (3) iterations in a row, or
   after `--iters` (100).

- **Only finished games that the search played alone give value targets**, as in cloning. They say what the
  expert's play is worth, which is what the search asks of the value head. So `--beta` stays constant and must be above 0;
  in `distill` it falls to 0. A game that spans an iteration mixes two neighbouring experts.
- **The gap is in battles, not games.** `search` wins every game it has played on `bench-v1`
  ([scores](metrics.md#the-turn-search-bots-scores)), so a gap in games could close while the policy still loses many more
  battles. `exit/game_gap` is logged too.
- **The gap is noisy.** 50 games are about 600 battles, a standard error of some 0.03 for the difference, more
  than the default tolerance. That is why it takes several iterations in a row. `--search-episodes` buys precision.
- **The raw policy samples** its actions, like a PPO evaluation; the search doesn't. Some of the gap is only that.
  `--greedy` evaluates the policy's most likely action instead.
- **What the search never does, the policy unlearns.** It does not freeze, so the policy won't either.

### How the network guides the search

`GuidedSearchBot` (`agents/ppo/analysis/guided_search.py`) is `SearchBot` with two hooks filled in. With both weights
at 0 it plans exactly like `bot:search`.

| | Where it counts | What is added | Flags |
|---|---|---|---|
| Policy | which plans the beam keeps | `prior-weight × ln p` per action, to an estimate in stat points. `p` is the policy mixed with a uniform share `explore`, so an action the policy never takes is expensive but not excluded | `--prior-weight` (1), `--explore` (0.05) |
| Value | every comparison of end states: candidates, lineups, rerolls | `value-weight × (V(end) − V(start of the plan))`, to the battle score in [−1, 1] | `--value-weight` (0.2), `--value-clip` (1), `--value-warmup` |

- **Scale of V.** V(s) is a discounted sum of the rewards of all battles to come, so it is not in [−1, 1]. Only
  the difference between end states of one turn matters: it is divided by the reward of a won battle and
  clipped to ±`value-clip` battles. At the default weight, one more battle won later on is worth 0.2 points.
- **A bad value head is worse than none.** Many end teams tie in the battles; without V the stronger-looking team
  wins the tie, with any weight above 0 V decides it. In a first check, a small network after six short
  iterations from scratch (3,072 states) lowered the search's share of battles won on `bench-v1` from 0.83 to
  0.77 even at weight 0.05, and to 0.70 at 0.5 (40 games each, a small search, one network). So V stays out of the search until
  `--value-warmup` value samples have been collected: 10,000 from scratch, 0 with `--init-from`, whose V is
  trained already. Whether that is enough is **not established**. If `exit/search_battle_win_rate` falls when
  `exit/value_weight` switches on, use `--value-weight 0`.
- **When V is read.** At the end of the shop, before end-of-turn abilities and the battle: the state in which the
  policy would end the turn, which is what V was trained on. V therefore includes the coming battle as well.
- **No look into the future.** The network sees planned copies, which draw their own luck, encoded as the env
  would encode them. Plans are reproducible, except with `--budget-ms`.

The weights are starting points, not tuned.

### Output and resuming

An ordinary run in the Optuna study `expert`. `latest.pt` is saved after every iteration, `best.pt` whenever the
**raw policy's** objective improves (`eval/bench/win_rate` with a benchmark), and `update_XXXX.pt` every
`--checkpoint-every` iterations, all kept, for a league. They load everywhere a PPO checkpoint does, `run.init_from` included.
The search's evaluation games are in `replays/search/`.

`--resume` continues from the last finished iteration, with the network, optimizer, the gaps so far, the best
objective and whether the value head already guides the search, and does nothing if the run has finished or
stopped. Give it the same arguments: only `--iters`, `--tolerance` and `--patience` may change. The value samples are not saved, so until a search game ends again
only the policy is trained.

### Speed

Milliseconds per label at the default `--beam 4 --k-ghosts 16`, one bot on one laptop core (rough: 60 labels each,
untrained networks, which also lead to different games; the mean of two runs, or both where they disagree
because other jobs had started):

| Search | The bot plays | A student that plays like `greedy` | A student that plays at random |
|---|---|---|---|
| `bot:search`, no network | 136 | 292 | 56 |
| guided, network 512 256 | 173 | 412 | 68 |
| guided, network 2048 1024 512 | 104 | 402, 527 | 82, 138 |

Undisturbed, the network added up to about 40% to a label; most of the time still goes into battles. The envs step in lockstep, so with
the defaults (128 steps) expect about a minute of labelling per iteration. The evaluation
comes on top: a game of the guided search took 7 s on one core, and its 50 games are spread over the workers,
while the raw policy's games run in the main process. To spend less: a smaller search (`--beam`, `--depth`, `--k-ghosts`), or fewer
`--n-steps` on more `--n-envs`, up to one per core.

### Protocol

1. Check the condition above.
2. Clone the search bot, then iterate, for three seeds:

   ```bash
   python -m agents.ppo.benchmark build --out scout.jsonl --seed 5000 --no-readme
   for s in 0 1 2; do
     python -m agents.ppo.distill --teacher bot:search --ghosts scout.jsonl --name bc-search-s$s --seed $s --hidden 2048 1024 512
     python -m agents.ppo.expert --init-from runs/bc-search-s$s/checkpoints/best.pt --name exit-s$s --seed $s --resume \
       --benchmark benchmarks/bench-v1.jsonl --ghosts scout.jsonl --ghosts-from runs/final --eval-episodes 200
   done
   ```
3. Rate the raw policies next to the clones, the search bot and PPO:

   ```bash
   python -m agents.ppo.league --dir runs/league-exit add runs/bc-search-s*/checkpoints/best.pt runs/exit-s*/checkpoints/best.pt
   python -m agents.ppo.league --dir runs/league-exit play --games 50
   ```

The guided search is not a league player: a checkpoint alone doesn't say how it was searched. Measure it in Python:

```python
from agents.ppo import load_checkpoint
from agents.ppo.analysis.guided_search import GuidedSearchBot
from agents.ppo.evaluation.benchmark import evaluate_benchmark, load_benchmark
from agents.ppo.evaluation.evaluate import head_to_head, summarize_records

model, _, _ = load_checkpoint("runs/exit-s0/checkpoints/best.pt", device="cpu")
ppo, _, _ = load_checkpoint("runs/final/checkpoints/best.pt", device="cpu")
bot = GuidedSearchBot(model, beam=4, k_ghosts=16, ghosts="scout.jsonl")
pool, _ = load_benchmark("benchmarks/bench-v1.jsonl")
print(evaluate_benchmark(bot, pool, 50)[0])
print(summarize_records(head_to_head(bot, ppo, 50)))    # its games against PPO's ghosts, as the league plays them
```

**Results: pending.** Nothing has been run; it needs the GPU server, and first the condition above.

| Player | `eval/bench/win_rate` (3 seeds) | `eval/bench/battle_win_rate` | League rating |
|---|---|---|---|
| `bc-search` (the start) | pending | pending | pending |
| `exit`, raw policy | pending | pending | pending |
| `exit`, guided search | pending | pending | not in the league |
| iterations until the gap closed | pending | | |

## Inspecting play

| Question | Tool |
|---|---|
| How did it play in the last eval? | `python -m agents.ppo.replay runs/<run>` summarises the latest evaluation games. Add `-e 0 --play [--battles-only] [--delay 0.5]` to step through game 0 |
| A specific eval? | `python -m agents.ppo.replay runs/<run>/replays/update_0099.jsonl` |
| How does it play now? | `python -m agents.ppo.watch runs/<run> --delay 0.5` plays a fresh game: board, last battle, top actions with V(s). Options: `--greedy`, `--episodes N`, `--seed S`, `--battles-only`, `--no-clear` |
| Against another policy? | `python -m agents.ppo.watch runs/<run> --vs runs/duel/checkpoints/latest_p1.pt` fights that policy's ghosts |
| An untrained baseline? | `python -m agents.ppo.watch --random` |
| Who beats whom? | TensorBoard `eval/vs_ghosts/*`, `eval/h2h_p0_vs_p1/*`, `eval/vs_imported/*`. In code: `head_to_head(model_a, model_b, 20)`. Across many checkpoints and bots: `python -m agents.ppo.league` ([metrics.md](metrics.md#ratings-league)) |
| What does it build, and how does that change? | `python -m agents.ppo.report runs/<run>`: one HTML page, see [analysis.md](analysis.md) |

On the server, run these inside `make shell`. Or copy the run to the laptop first:
`scp -r sas:<repo-dir>/runs/<run> runs/`.

## Scripted baseline bots

`agents/baselines/` holds four players that don't learn. They are fixed reference opponents: the
same seed always gives the same game, so their results don't drift over time.

| Bot | Strategy | Role |
|---|---|---|
| `greedy` | merge duplicates on the team; buy shop pets that stack onto a duplicate; buy the strongest pet (attack + health) into a free slot; when the team is full and the shop's best pet beats the weakest team pet, sell the weakest; spend leftover gold on food for the front pet; end turn | a strong, simple reference (the planned ratings anchor) |
| `stacker` | levels its 1–2 core pets (highest level, then xp): stacks copies and duplicates onto them first, fills empty slots, then rerolls (at most 4 times per turn, only while a copy would still be affordable) looking for more copies; food goes on the best core pet; never sells | a levelling-focused style |
| `buy_one` | buys one pet per turn (leftmost affordable, else stacked onto a duplicate), nothing else | a weak floor |
| `search` | plans the whole turn by beam search and keeps the end team that wins the most simulated battles ([below](#the-turn-search-bot)) | the strongest non-learning reference, but slow |

The first three list the actions they want in order of preference. They play the first one that
`info["action_mask"]` allows, and end the turn when none is allowed. No bot ever takes an illegal
action. The bots implement the `Policy` protocol (`agents/ppo/evaluation/evaluate.py:71`), and
`play_episode` accepts either a network or a `Policy` (`agents/ppo/evaluation/evaluate.py:96`). Anything built
on it (`evaluate`, `ghosts_from`, `watch`) can therefore take a bot. A bot's step records show its
action with probability 1 and value 0.

```bash
python -m agents.baselines.play --bot greedy --games 300 --seed 0
python -m agents.baselines.play --bot stacker --games 500 --save-ghosts ghosts/stacker.jsonl
```

The CLI plays games on env seeds `seed … seed + games − 1` against **random teams**. It prints the
game win rate (`eval/win_rate`) and the battle win rate (`eval/battle_win_rate`), as defined in
[metrics.md](metrics.md#scripted-bots-vs-random-teams). `--save-ghosts` writes every team the bot
fought with, one per battle, as a `GhostPool` file (`sap/ghosts.py` format):
- The header records `bot`, `games`, `seed` and the engine stamp.
- All the ghosts are in the frozen group, so none is evicted, with source `BOT_SOURCE = -3`.
- Load the file with `GhostPool.load` or `GhostPool.import_frozen`. A file from another engine
  version is refused.

In Python:

```python
from agents.baselines import make_bot
from agents.ppo import play_episode
from sap.env import SapEnv

rec = play_episode(make_bot("greedy"), SapEnv(), seed=0, record_frames=False)
```

### The turn-search bot

`search` (`agents/baselines/search.py`) plans a whole shop turn on copies of the game, then plays the
plan one action at a time:

1. **Beam search** over the legal buy, sell, combine and food actions: `--beam` nodes per depth (16),
   at most `--depth` actions (12). A cheap estimate ranks the nodes: team stats, tiers, experience,
   levels and perks, plus what the unspent gold could still buy. The greedy bot's turn is always a
   candidate too.
2. **Battles** score the end teams. Each candidate gets its end-of-turn abilities, then fights ghosts
   from rounds ±1 of the pool given by `--ghosts`; the score is the mean of +1 win, 0 draw, −1 loss.
   Every candidate fights 8 ghosts and the best 6 fight all `--k-ghosts` (32). Equal scores go to the
   team with the better estimate.
3. **Lineup.** The best two try other orders with `move` actions, judged by the same battles. Moves
   are kept out of the beam because their permutations would crowd out purchases.
4. **Reroll.** From a few states that can still pay for a reroll and a pet, it rerolls a copy, lets
   the greedy bot finish the turn, and averages 4 such samples. If that beats the best plan, the plan
   ends in a reroll.

It plans again at the start of a round, after a reroll, and whenever the game is not in the state
the plan expected (a random ability or a level-up pet came out differently). It never freezes.

**It does not see the future.** Copies draw from their own random generator, so the bot can't know
what the real reroll, level-up or random ability will give.

**It is reproducible**: the ghosts, the battle seeds and the luck on copies are all fixed by `seed`.
The exception is `--budget-ms`, a limit on thinking time per turn. The bot then plays the best plan
found in time, which depends on the machine. The default is no limit.

**It only looks at this turn.** The score is the next battle, so it doesn't save up for a later
round, except through the tie-break on team strength.

```bash
python -m agents.baselines.play --bot search --beam 16 --ghosts benchmarks/bench-v1.jsonl --games 20
python -m agents.baselines.play --bot search --budget-ms 500 --games 20
python -m agents.ppo.league add bot:search
```

The CLI also prints actions per second and milliseconds per turn, counting only the bot's own
thinking. `bot:search` in the league and in `python -m agents.ppo.benchmark eval` uses the default
settings, with `bench-v1` as its ghosts. Scores and speed are in
[metrics.md](metrics.md#the-turn-search-bots-scores). In Python, `make_bot("search", beam=8,
ghosts=pool)` takes a path or a `GhostPool`, and `SearchBot.plan(game)` returns the plan without
playing it.

## Analysing runs in `notebooks/PPO.ipynb` or a notebook

```python
from agents.ppo import load_runs, load_metrics, load_checkpoint

runs = load_runs()                            # study "ppo" as a DataFrame: value, state, params_*, user_attrs_*
tuning = load_runs(study_name="ppo-tune")
m = load_metrics("runs/server-selfplay-01")   # metrics.jsonl, indexed by update
m["eval/battle_win_rate"].dropna().plot()
model, cfg, ckpt = load_checkpoint("runs/server-selfplay-01/checkpoints/best.pt")
```

# Training the PPO agent

[← Documentation home](../README.md#documentation)

`agents/ppo/` is a from-scratch PPO; [PPO.ipynb](../PPO.ipynb) walks through the code. This page
covers running it: from Python, from the `run.py` CLI, what a run writes, resuming, and inspecting
how the agent plays. For the server see [deploy/README.md](../deploy/README.md). For hyperparameter
search see [tuning.md](tuning.md).

## From Python

```python
from agents.ppo import PPOConfig, train

result = train(PPOConfig(n_updates=300), "baseline")                   # tracked run -> runs/baseline/
train(PPOConfig(n_updates=300, n_policies=2), "duel")                 # two agents trained against each other
train(PPOConfig(n_updates=300, opponent="random"), "random")          # the original: random opponent teams
train(PPOConfig(benchmark="benchmarks/bench-v1.jsonl"), "bench")  # objective: games won vs the benchmark
result.best_objective   # best objective seen (the Optuna trial value): eval/bench/win_rate with a
                        # benchmark, else eval/battle_win_rate (with a warning)
```

Opponents are **ghosts** by default. This is self-play as in Super Auto Pets: each player fights a
snapshot of a team another player built at the same round ([architecture.md](architecture.md#self-play-with-ghosts)). `PPOConfig` in
`agents/ppo/config.py` holds every hyperparameter, with comments.

Async envs spawn subprocesses, so on Windows scripts need an `if __name__ == "__main__":` guard.
Use `run.py` (below) rather than a notebook for anything long.

## `run.py`: one long, resumable run

```
python -m agents.ppo.run --name final --updates 5000
python -m agents.ppo.run --name final --updates 5000 --resume       # after a crash/interrupt
python -m agents.ppo.run --name final --updates 5000 --from-trial ppo-tune:7
python -m agents.ppo.run --help                                     # all flags
```

| Flag | `PPOConfig` field | Default |
|---|---|---|
| `--name` | run directory `runs/<name>/` | a timestamp |
| `--resume` | continue `runs/<name>/checkpoints/latest*.pt` | off |
| `--updates` | `n_updates` | 1000 |
| `--lr` | `lr` | 2.5e-4 |
| `--entropy-coef` | `entropy_coef` | 0.01 |
| `--clip-eps` | `clip_eps` | 0.2 |
| `--gae-lambda` | `gae_lambda` | 0.95 |
| `--n-epochs` | `n_epochs` | 4 |
| `--n-envs` | `n_envs` (env worker processes, ~ physical cores) | 8 |
| `--n-policies` | `n_policies` (P > 1: P agents trained against each other) | 1 |
| `--opponent` | `opponent`: `ghosts` (self-play) or `random` | ghosts |
| `--seed` | `seed` | 0 |
| `--eval-every` | `eval_every` (updates between evaluations, 0 = never) | 25 |
| `--eval-episodes` | `eval_episodes` (games per evaluation, for each opponent kind) | 200 |
| `--benchmark FILE` | `benchmark`: a benchmark file ([benchmarks/README.md](../benchmarks/README.md)). Policy 0 plays `eval_episodes` games against it at each eval, and its game win rate `eval/bench/win_rate` becomes the objective. A benchmark from another engine is always refused | – (old objective, with a warning) |
| `--checkpoint-every` | `checkpoint_every` | 50 |
| `--keep-checkpoints` | `keep_checkpoints` (numbered checkpoints kept, 0 = all) | 3 |
| `--runs-dir` | `runs_dir` | runs |
| `--hidden N [N ...]` | `hidden` (trunk layer sizes) | 2048 1024 512, or the `--init-from` checkpoint's |
| `--arch` | `arch` (`network.ARCHS` key) | mlp |
| `--init-from CKPT` | `init_from`: start every policy from these weights (fresh optimizer, update 0). Ignored when `--resume` finds a checkpoint | – |
| `--ghosts-from RUN\|FILE` | `ghosts_from`: a saved ghost pool loaded as frozen opponents (repeatable) | – |
| `--ghost-frozen-prob` | `ghost_frozen_prob`: chance an opponent is one of those frozen ghosts | 0.2 |
| `--allow-engine-mismatch` | `allow_engine_mismatch`: load checkpoints and ghost pools saved by a different engine version (`--resume`, `--init-from`, `--ghosts-from`) with a warning instead of an error ([architecture.md](architecture.md#engine-version)) | off |
| `--log-rollouts-every K` | `log_rollouts_every`: keep every K-th rollout as `rollouts/update_XXXX.npz` (0 = never) | 0 |
| `--from-trial STUDY:N` | the tuned params (`lr, entropy_coef, clip_eps, gae_lambda, n_epochs`) of Optuna trial N | – |
| `--params-json JSON\|FILE` | any `PPOConfig` fields, inline (`'{"lr": 1e-4}'`) or from a `.json` file | – |
| `--storage` | Optuna storage `--from-trial` reads | `sqlite:///<runs-dir>/optuna.db` |

**Precedence**, lowest to highest: `PPOConfig` defaults, then `--from-trial`, then `--params-json`,
then explicit flags. So `--from-trial ppo-tune:7 --lr 1e-4` uses trial 7's params, except `lr`.
`--from-trial` only copies the five tuned params. The trial's own `n_updates`, `n_envs`, etc. are
not copied.

**Evaluation cost.** Each evaluation plays `eval_episodes` games against random teams. With
`--benchmark` it plays `eval_episodes` more against the benchmark, and with ghosts `eval_episodes`
more against the live ghost pool. So a self-play eval with a benchmark and the default of 200 plays
600 games. An untrained network takes about 0.3–0.4 s per game on a laptop CPU, and trained agents
survive more rounds, so expect an eval to take a few minutes. If that is too slow, use
`--eval-every 50`. Lowering `--eval-episodes` makes the objective noisier: at a win rate of 0.5,
200 games give a standard error of about 0.035. Eval games vs random teams use fixed seeds
(`seed + 10000 + i`), so evaluations of one run are comparable over time. Benchmark games use the
same seeds (`10000 + i`) for every run, so runs are comparable with each other too.

## What a run writes

```
runs/
  optuna.db                     every run is a trial (study "ppo"); tuning uses "ppo-tune"
  <run>/
    config.json                 the PPOConfig
    metrics.jsonl               one JSON line per update
    tb/                         TensorBoard event files
    replays/update_XXXX.jsonl   the evaluation games vs random teams, every decision + frame recorded
    replays/vs_ghosts/          the same evals vs the live ghost pool (no frames)
    replays/vs_imported/        ... vs the frozen --ghosts-from ghosts, when there are any
    replays/h2h_p0_vs_p1/       ... policy 0 vs policy 1's ghosts, with n_policies > 1
    ghosts/latest.jsonl         the self-play ghost pool (each eval + on exit; restored by --resume)
    ghosts/update_XXXX.jsonl    a snapshot of the pool at each eval
    rollouts/update_XXXX.npz    with --log-rollouts-every: raw PPO rollouts (agents/ppo/datasets.py)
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
  the next update. With no checkpoint it starts fresh. Once the run has reached `--updates` it
  exits at once with "nothing to do". That is why the server always passes `--resume`.
- `latest.pt` records the last update whose PPO step **finished**. An update cut off mid-rollout
  (Ctrl+C, SIGTERM, a crash) is redone on resume, not skipped.
- `latest.pt` is written at every evaluation and on exit. After a hard kill (power cut, OOM-kill)
  you lose up to `eval_every` updates.
- The self-play ghost pool is restored from `ghosts/latest.jsonl` ("restored N ghosts" in the log),
  frozen `--ghosts-from` imports included, so they aren't imported twice. After a hard kill it is
  the pool of the last eval. Runs from before pools were saved rebuild theirs within a few updates.
- Not persisted: the RNG state.
- Writes append to the same `runs/<name>/` directory. Each launch opens a **new** Optuna trial,
  because Optuna can't resume a trial. One long run with restarts shows up as several trials.
- Hyperparameter flags are re-read on every launch. Keep them the same for the whole run. To change
  them, start a new `--name`.
- SIGTERM (`docker stop`, `systemctl stop`) is handled like Ctrl+C: `latest.pt` is saved, the trial
  is marked FAIL and the exit code is 130, so a restart-on-failure supervisor brings it back.
- An Optuna storage error after startup (the study deleted in the dashboard, a locked `optuna.db`)
  logs a warning and training continues. Checkpoints, metrics and TensorBoard don't depend on Optuna.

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

`agents/baselines/` holds three players that don't learn. They are fixed reference opponents: the
same seed always gives the same game, so their results don't drift over time.

| Bot | Strategy | Role |
|---|---|---|
| `greedy` | merge duplicates on the team; buy shop pets that stack onto a duplicate; buy the strongest pet (attack + health) into a free slot; when the team is full and the shop's best pet beats the weakest team pet, sell the weakest; spend leftover gold on food for the front pet; end turn | a strong, simple reference (the planned ratings anchor) |
| `stacker` | levels its 1–2 core pets (highest level, then xp): stacks copies and duplicates onto them first, fills empty slots, then rerolls (at most 4 times per turn, only while a copy would still be affordable) looking for more copies; food goes on the best core pet; never sells | a levelling-focused style |
| `buy_one` | buys one pet per turn (leftmost affordable, else stacked onto a duplicate), nothing else | a weak floor |

Each bot lists the actions it wants in order of preference. It plays the first one that
`info["action_mask"]` allows, and ends the turn when none is allowed, so it never takes an illegal
action. The bots implement the `Policy` protocol (`agents/ppo/evaluate.py:67`), and
`play_episode` accepts either a network or a `Policy` (`agents/ppo/evaluate.py:92`). Anything built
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

## Analysing runs in `PPO.ipynb` or a notebook

```python
from agents.ppo import load_runs, load_metrics, load_checkpoint

runs = load_runs()                            # study "ppo" as a DataFrame: value, state, params_*, user_attrs_*
tuning = load_runs(study_name="ppo-tune")
m = load_metrics("runs/server-selfplay-01")   # metrics.jsonl, indexed by update
m["eval/battle_win_rate"].dropna().plot()
model, cfg, ckpt = load_checkpoint("runs/server-selfplay-01/checkpoints/best.pt")
```

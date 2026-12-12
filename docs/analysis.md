# Looking at the collected data, and reusing it

[← Documentation home](../README.md#documentation)

Training keeps more than curves. This page covers what a run stores about the games it plays, how
to see it (an HTML report, or DataFrames in a notebook), and how to reuse it to train other models:
saved ghost pools, distillation, warm starts, logged rollouts and a battle dataset.

## What a run stores

| Where (`runs/<run>/`) | What | Written |
|---|---|---|
| `replays/update_XXXX.jsonl` | eval games vs random teams: every decision, the policy's top actions, V(s), text frames | every eval |
| `replays/vs_ghosts/`, `replays/vs_imported/`, `replays/h2h_p0_vs_p1/` | the other evals (vs the live pool, vs imported ghosts, policy 0 vs policy 1), without frames | every eval, when that eval runs |
| `ghosts/latest.jsonl`, `ghosts/update_XXXX.jsonl` | the self-play ghost pool: every team, its round, who built it (`source`) and its group (`recent`, `history`, `frozen`) | every eval + on exit |
| `rollouts/update_XXXX.npz` | raw PPO rollouts (obs, masks, actions, log-probs, values, rewards, dones) | every K-th update with `run.log_rollouts_every=K` |
| `metrics.jsonl`, `tb/` | scalar metrics | every update |

Each battle in a replay records both teams as structured data (`battle["team"]`,
`battle["opponent_team"]`: name, attack, health, level, perk, tier and the raw `Pet` fields, via
`sap/serialize.py`). Replays written before that change are still read: the loaders parse the teams
back out of the text frames.

Rollout logging is off by default. It costs about 190 bytes per transition, so with the default
batch (8 envs × 128 steps) about 0.2 MB per logged update. `run.log_rollouts_every=10` on a
5000-update run is about 100 MB.

## The report

```
python -m agents.ppo.report runs/<run>                          # -> runs/<run>/report.html
python -m agents.ppo.report runs/a runs/b -o runs/compare.html   # compare runs (or models)
make report NAME=<run>                                           # on the server; then scp the html
```

One self-contained HTML file, with no server needed. Open it in a browser. Every chart has a
"Show the numbers" table under it. Sections:

| Section | What it answers |
|---|---|
| Overview | per run: updates done, network, latest and best eval, whether a ghost pool was saved |
| Learning curves | the eval yardsticks (vs random teams, vs the pool, vs imported ghosts, head-to-head), rounds survived, return, entropy, pool size, overlaid across runs |
| Win rate by round | where in the game the agent wins and loses (last 3 evals pooled, one line per eval kind) |
| The meta | which pets fill the team at each round, how that changed over training, team strength and level vs the opponents' |
| Action mix | how actions are spent over training (buys, stacks, moves, rolls, freezes, end turn) |
| Most common teams | order-free compositions in recent evals with their battle win rate |
| Ghost pool | ghosts per round by who built them, their strength by round per source, the pool's pet mix |
| Policies | with several policies: training win rate and entropy per policy |

## In a notebook

```python
from agents.ppo.analysis import load_run, load_ghosts, ghost_teams, action_shares

d = load_run("runs/baseline")   # one pass over every replay file ("latest" or a list of updates also work)
d.games      # one row per game:   kind, update, won, wins, losses, rounds, ret, invalid, ...
d.battles    # one row per battle: kind, update, round, outcome, opponent_source, team, opponent,
             #                     composition, strength, opp_strength, mean_level
d.pets       # one row per pet that fought: kind, update, round, outcome, slot, name, attack, health, level, perk
action_shares(d.actions)        # share of each action kind per (kind, update)

g = load_ghosts("runs/baseline")               # pets of ghosts/latest.jsonl ("all" = every snapshot)
ghost_teams(g)                                 # one row per ghost: round, source, group, size, strength
```

`kind` is `random`, `vs_ghosts`, `vs_imported` or `h2h_p0_vs_p1`.

## Reusing the data for training

### Continue against the same opponents (ghost pools)

`--resume` restores the run's own pool. To start a **new** run against an older run's teams:

```
python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name next "selfplay.ghosts_from=[runs/final,runs/other]" [selfplay.ghost_frozen_prob=0.3]
```

Imported ghosts are **frozen**: never evicted, tagged `source = -2`, drawn with probability
`selfplay.ghost_frozen_prob` (0.2), and fought by every policy. The run also logs
`eval/vs_imported/battle_win_rate`, policy 0 against the imported ghosts alone. Runs that import
the same pool get a fixed, comparable yardstick that a self-play win rate can't give you. To rank
runs, use a benchmark file instead (`eval.benchmark`, [benchmarks/README.md](../benchmarks/README.md)).

### A new architecture: distillation

Old rollouts can't be fed back into PPO (it's on-policy), but the knowledge sits in the checkpoints.
Distillation trains a new network to imitate a trained one:

```
python -m agents.ppo.distill --teacher runs/final/checkpoints/best.pt --name student --hidden 512 256
python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name student-ppo run.init_from=runs/student/checkpoints/best.pt --resume
```

- The loss is KL(teacher ‖ student) on the masked action distributions, plus MSE to the teacher's V(s).
- States come from live games played partly by the teacher and partly by the student (DAgger: the
  teacher's share `--beta` decays from 1 to 0). Or `--from-rollouts runs/X` relabels logged
  rollouts without playing.
- distill's `--ghosts-from` sets the opponents. The default is random teams.
- Watch `distill/kl` falling and `distill/agree` (student argmax = teacher argmax) rising. The
  student's `eval/battle_win_rate` approaches the teacher's (`eval/teacher_battle_win_rate`, logged
  at the first iteration). Runs are trials in the Optuna study `distill`.
- `--teacher bot:greedy` (or `bot:search`, any scripted bot) clones a bot instead of a checkpoint, as a warm
  start for PPO: [training.md](training.md#behaviour-cloning-warm-start).
- New architectures go in `agents/ppo/core/network.py`: add a constructor to `ARCHS` and pass `--arch`
  to distill (`run.arch=` to `run.py`).

### Warm start

`run.init_from=CKPT` loads weights only: no optimizer state, and the update counter starts at 0. It
takes the network shape from the checkpoint unless a config file or override sets `run.hidden`,
`run.arch` or `run.shared_trunk`. A checkpoint
whose network doesn't fit fails with a pointer to `distill`. Use it to fine-tune a distilled student,
or a cloned bot ([training.md](training.md#behaviour-cloning-warm-start)), or to restart training with different hyperparameters without losing what was learned.

### Logged rollouts: offline RL and sequence models

```python
from agents.ppo.analysis.datasets import load_rollouts
r = load_rollouts("runs/logged")   # obs (R, T, N, S) float16, masks bool, actions, log_probs, values, rewards, dones
```

Column n of a file is seat n's trajectory. Episodes cross file boundaries, so each file holds
episode fragments. `obs` is float16, so cast it to float32 before use. `seat_policy` says which
policy played each column. This is the raw material for offline RL (CQL/IQL), Decision Transformer
style models, or `distill --from-rollouts`.

### Battle dataset

```
python -m agents.ppo.datasets battles runs/final runs/other -o battles.csv.gz
python -m agents.ppo.datasets battles runs/final --simulate 50000 -o battles.csv.gz
python -m agents.ppo.datasets rollouts runs/logged          # what's logged, and its size
```

One row per battle:
- `run`, `kind`, `update`, `round`, `outcome` (from the team's side), `opponent_source`
- `t{1..5}_{name,attack,health,level,perk,tier}` for the team, and `o{1..5}_*` for the opponent

`--simulate N` fights N random pairs of same-round ghosts from each run's saved pool through the
battle engine. It's cheap, and gives a large set for a battle-outcome model (which team wins?) or
for analysing the meta.

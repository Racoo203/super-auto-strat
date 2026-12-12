# Command cheat sheet

[← Documentation home](../README.md#documentation)

Every command in one place, in the order you usually need them. Each table says **where** the
command runs. For the why behind each step, follow the links to the guides in the
[README](../README.md#documentation).

**Where:** *laptop* is your own machine (a prompt like `PS C:\...>` or `you@laptop %`). *server* is
the GPU PC after `ssh sas` (a prompt like `<user>@<host>:~$`), inside the repo directory
`<repo-dir>`. *server shell* means inside `make shell` on the server. The `sas` alias and its
tunnels are set up in [remote-access.md](remote-access.md).

## 1. Play and develop locally

Guide: [engine.md](engine.md)

| Command | Where | What it does |
|---|---|---|
| `uv sync` (or `python -m pip install -r requirements.txt`) | laptop | install the locked dependencies (Python 3.13) |
| `python main.py` | laptop | play the game in the terminal |
| `uv run python -m pytest -q` | laptop | run the test suite |

## 2. Train locally

Guide: [training.md](training.md)

| Command | Where | What it does |
|---|---|---|
| `python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name <run> run.n_updates=300` | laptop | one tracked training run → `runs/<run>/`, its resolved config in `config.yaml` |
| `python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name <run> run.n_updates=300 --resume` | laptop | continue it after an interrupt (no-op once finished; refuses a changed config unless `--force`) |
| `python -m agents.ppo.run --config configs/experiments/reinforce.yaml --name <run>` (or `a2c.yaml`) | laptop or server | the same run with a vanilla policy gradient instead of PPO ([training.md](training.md#is-ppo-worth-it-the-policy-gradient-baselines)) |
| `python -m agents.dqn.run --config configs/experiments/dqn.yaml --name <run> [--resume]` | laptop or server shell | the same run with a masked n-step double DQN, same arguments as `agents.ppo.run`. Read its run condition first ([training.md](training.md#the-masked-dqn-baseline)) |
| `python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --print-config` | laptop | the resolved config as YAML; every key is in `agents/ppo/config.py`, overrides are `group.key=value` ([training.md](training.md#configuration)) |
| `python -m agents.ppo.replay runs/<run>` | laptop | summary of the latest evaluation games; `-e 0 --play` steps through one |
| `python -m agents.ppo.watch runs/<run> --delay 0.5` | laptop | watch the policy play a fresh game live |
| `python -m agents.baselines.play --bot greedy --games 300 --seed 0 [--save-ghosts <path>.jsonl]` | laptop | a scripted bot (`greedy`, `stacker`, `buy_one`) vs random teams: game and battle win rate; optionally its teams as a ghost pool ([training.md](training.md#scripted-baseline-bots)) |
| `python -m agents.baselines.play --bot search --beam 16 --ghosts benchmarks/bench-v1.jsonl --games 20 [--budget-ms 500]` | laptop | the turn-search bot: strong, but about 3 s per turn without a budget ([training.md](training.md#the-turn-search-bot)) |
| `tensorboard --logdir runs` | laptop | training curves at http://localhost:6006 |
| `optuna-dashboard sqlite:///runs/optuna.db` | laptop | every run as a trial at http://localhost:8080 |
| `python -m agents.ppo.report runs/<run> [runs/<other>]` | laptop | HTML report: curves, win rate by round, pet meta, action mix, ghost pool |

## 3. Deploy to the server

Guide: [deploy/README.md](../deploy/README.md)

| Command | Where | What it does |
|---|---|---|
| `git push` | laptop | publish the code; CI runs the tests on Ubuntu |
| `ssh sas` | laptop | log in to the server, with the dashboard tunnels open |
| `cd <repo-dir> && git pull` | server | fetch the new code |
| `cp .env.example .env && nano .env` | server | first time only: `RUN_NAME`, `CONFIG`, `N_ENVS`, … |
| `make check` | server | driver, Docker, GPU-in-container preflight |
| `make test` / `make gpu` / `make smoke` | server | tests in the image / which device / 2-update GPU run + resume |
| `make up` | server | build, start (or resume) training plus both dashboards |
| `make logs` | server | follow training (Ctrl+C stops following, not training) |
| `make ps` / `nvidia-smi` | server | container status / GPU load |
| `make stop` | server | stop training gracefully (saves `latest.pt`), dashboards stay up |
| `git pull && make restart` | server | deploy new code: resumes the **same** `RUN_NAME` with it |
| `make down` | server | stop everything, dashboards included |
| `make shell` | server | a shell in the image, for replay/watch and one-off scripts |

## 4. Monitor from the laptop

Guide: [monitoring.md](monitoring.md)

| Command | Where | What it does |
|---|---|---|
| `ssh sas` (or `ssh -N sas` for the tunnel only) | laptop | forwards ports 6006 and 8080 while it stays open |
| http://localhost:6006 | laptop browser | TensorBoard: read `eval/bench/win_rate` (the objective) and `eval/battle_win_rate` (sanity floor) |
| http://localhost:8080 | laptop browser | Optuna dashboard. **Never delete a study or trial while something is writing to it** |

## 5. Tune hyperparameters

Guide: [tuning.md](tuning.md)

| Command | Where | What it does |
|---|---|---|
| `make stop` | server | free the GPU first: only one of train / tune / validate at a time |
| `make tune` | server | Optuna search in the background (study `ppo-tune`, settings and search space from `TUNE_CONFIG`, args from `TUNE_ARGS`). Rerunning it continues the study |
| `make tune-logs` / `make tune-stop` | server | follow it / stop it gracefully |
| `make validate` | server | rerun the top 3 trials with seeds 1 2 3 for 500 updates (`VALIDATE_ARGS`) |
| `make validate-logs` / `make validate-stop` | server | follow it (summary table at the end) / stop it; rerun to continue |
| `python -m agents.ppo.sweep --config configs/sweeps/capacity.yaml [--dry-run]` | server shell | train every variant × seed of a sweep file; rerun to continue ([training.md](training.md#sweeps)) |
| `python scripts/capacity_report.py --config configs/sweeps/capacity.yaml` | laptop or server shell | plots and `summary.csv` of a network sweep in `runs/<sweep>-report/` (also `entity.yaml`) |
| `python -m agents.ppo.validate --dry-run` | server shell | the validation plan and the summary so far, without training |

## 6. Final run

Guide: [tuning.md](tuning.md#3-launch-the-final-run-with-the-tuned-params)

| Command | Where | What it does |
|---|---|---|
| `nano .env`: new `RUN_NAME`, `EXTRA_ARGS=--from-trial ppo-tune:<N>` | server | train with trial N's tuned hyperparameters |
| `make up` then `make logs` | server | start it; the first log line prints the params it took from the trial |

## 7. Analyse and back up

Guide: [analysis.md](analysis.md)

| Command | Where | What it does |
|---|---|---|
| `make backup` | server | tarball of `runs/` (checkpoints, metrics, `optuna.db`) in `backups/` |
| `scp -r sas:<repo-dir>/runs/<run> runs/` | laptop | copy one run to the laptop (or `rsync -avz` on macOS/Linux) |
| `scp sas:<repo-dir>/runs/optuna.db runs/` | laptop | copy the Optuna database (all studies) |
| `python -m agents.ppo.replay runs/<run>` / `python -m agents.ppo.watch runs/<run>` | laptop or server shell | inspect how it plays |
| `notebooks/PPO.ipynb`: `load_runs()`, `load_metrics("runs/<run>")` | laptop | compare runs and plot curves as DataFrames |
| `make report NAME=<run>` | server | `runs/<run>/report.html`; then `scp sas:<repo-dir>/runs/<run>/report.html .` |

## 8. Reuse data for training

Guide: [analysis.md](analysis.md#reusing-the-data-for-training)

| Command | Where | What it does |
|---|---|---|
| `python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name <new> "selfplay.ghosts_from=[runs/<old>]"` | laptop or server | train against an older run's saved ghosts (frozen), with `eval/vs_imported/*` as a shared yardstick |
| `python -m agents.ppo.run --name <new> eval.benchmark=benchmarks/bench-v1.jsonl` | laptop or server | train with the benchmark objective (`eval/bench/win_rate`); `configs/base.yaml` already sets it |
| `python -m agents.ppo.benchmark build --out benchmarks/bench-vN.jsonl [--checkpoint runs/<run>]` | laptop | build a new benchmark file (never overwrites; adds a row to `benchmarks/README.md`) |
| `python -m agents.ppo.benchmark eval benchmarks/bench-v1.jsonl bot:greedy` | laptop or server | score a bot or a checkpoint against a benchmark |
| `python -m agents.ppo.league add runs/<run> bot:search [--name <id>]` | laptop or server | register players in the ratings league (`runs/league/`, or `--dir`); `bot:greedy` = 1000 is the anchor |
| `python -m agents.ppo.league play --games 50` | laptop or server | play each new player against the anchor and its 6 nearest-rated players, then write `ratings.csv` and `winrate_matrix.csv` ([metrics.md](metrics.md#ratings-league)) |
| `python -m agents.ppo.league ratings` | laptop or server | refit and rewrite the ratings without playing |
| `python -m agents.ppo.distill --teacher runs/<run>/checkpoints/best.pt --name <student> --hidden 512 256` | laptop or server | distill a trained policy into a new network |
| `python -m agents.ppo.distill --teacher bot:greedy --name <student> --hidden 2048 1024 512` | laptop or server | clone a scripted bot into a network ([training.md](training.md#behaviour-cloning-warm-start)); `bot:search` is slow |
| `python -m agents.ppo.expert --init-from runs/<student>/checkpoints/best.pt --name <run> --benchmark benchmarks/bench-v1.jsonl [--resume]` | server shell | expert iteration: the network learns from a search guided by itself, until the search adds nothing. Slow; read its run condition first ([training.md](training.md#expert-iteration)) |
| `python -m agents.ppo.run --config configs/experiments/bc-finetune.yaml --name <ft> --resume run.init_from=runs/<student>/checkpoints/best.pt` | laptop or server | PPO from that clone, with a KL penalty toward it for the first 200 updates |
| `python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name <ft> run.init_from=<ckpt>` | laptop or server | warm-start PPO from a checkpoint (weights only) |
| `python -m agents.ppo.run ... run.log_rollouts_every=10` | laptop or server | also keep raw rollouts for offline RL |
| `python -m agents.ppo.datasets battles runs/<run> --simulate 20000 -o battles.csv.gz` | laptop or server | one row per battle, for battle-outcome models |

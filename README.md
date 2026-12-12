# Super Auto Strat

An auto-battler game inspired by Super Auto Pets, plus an AI that learns to play it.

The repo has three parts:

1. **The game.** A text-based auto-battler: buy pets in a shop, arrange your team, and watch it
   fight. You can play it in the terminal.
2. **A Gymnasium environment** (`SuperAutoStrat-v0`) that turns the game into actions, observations
   and rewards an RL agent can use.
3. **A PPO agent, written from scratch**, that learns the game by playing against copies of its
   own past teams (self-play). It trains on a GPU server in Docker, which you manage over SSH from
   a laptop.

## How it fits together

```
 you ──► main.py ─┐
                  ▼
           ┌─────────────┐      ┌──────────────┐      ┌───────────────────┐      ┌──────────────────┐
           │ game engine │ ◄─── │ environment  │ ◄─── │ PPO agent         │ ◄─── │ Docker on the    │
           │ sap/        │      │ sap/env/     │      │ agents/ppo/       │      │ GPU server       │
           │ rules, shop,│      │ actions,     │      │ training loop,    │      │ make up / logs,  │
           │ battles     │      │ mask, obs    │      │ self-play, evals  │      │ dashboards       │
           └─────────────┘      └──────────────┘      └─────────┬─────────┘      └──────────────────┘
                                                                ▼
                                                    runs/<run>/  checkpoints, metrics,
                                                                 replays, ghost pool
```

The full picture, layer by layer: [docs/architecture.md](docs/architecture.md).

## Quick start (laptop)

You need Python 3.13 and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
uv sync                          # install the locked dependencies (or: pip install -r requirements.txt)
python main.py                   # play the game in the terminal
python -m pytest -q              # run the tests

# a short training run, then watch the agent play
python -m agents.ppo.run --config configs/experiments/baseline-selfplay.yaml --name first-try \
    run.n_updates=50 eval.every=10 eval.episodes=10
python -m agents.ppo.watch runs/first-try --delay 0.5
```

Prefix the `python` commands with `uv run` if you installed with uv and haven't activated its
virtual environment. Everything a run produces lands in `runs/first-try/`.

## The usual workflow

```
develop on the laptop ─► push ─► train on the server ─► tune ─► final run ─► analyse & reuse
   engine.md               deploy/README.md            tuning.md              analysis.md
   training.md             monitoring.md
```

1. **Develop locally.** Change the game or the agent, run the tests and a short training run.
2. **Deploy.** `git push` (CI runs the tests), then `git pull && make up` on the server.
3. **Monitor.** TensorBoard and the Optuna dashboard, tunnelled to the laptop over SSH.
4. **Tune.** An Optuna search, then rerun the best few configs with more seeds.
5. **Final run.** A long run with the winning hyperparameters.
6. **Analyse.** An HTML report of what the agent builds, plus replays, and data you can reuse to
   train other models.

## Documentation

Read these in order the first time. After that, jump to whatever you need.

### Understand the project

| Guide | What you'll learn |
|---|---|
| [System explorer](docs/system/index.html) | one page that maps the whole system: diagrams of the engine, a round, the training loop and self-play; the action table, the observation vector and every config key, generated from the code (open the file in a browser)
| [Game rules](docs/game-rules.md) | how the game is played: shop, levelling, battles, abilities, food |
| [Architecture](docs/architecture.md) | how the code is organised, what happens in a training update, how self-play works, how to extend it |
| [Glossary](docs/glossary.md) | ghost, seat, update, trial, objective… every term in one place |
| [Fidelity](docs/fidelity.md) | where the engine still differs from the real Turtle Pack, and which branch fixes each difference |
| [Roadmap](docs/roadmap.md) | what comes now, next and later, one branch per item |
| [Decision records](docs/decisions/README.md) | why ghost self-play, why this objective, why a flat MLP (and the entity encoder that may replace it), why PBT this way |

### Use it

| Guide | What you'll learn |
|---|---|
| [The engine and environment](docs/engine.md) | install, play, drive the game and the Gym env from Python |
| [Training](docs/training.md) | `run.py` and its flags, what a run writes to disk, resuming, a warm start from a scripted bot, learning from a guided search, watching replays |
| [Monitoring](docs/monitoring.md) | the dashboards, and which metrics actually matter |
| [Tuning](docs/tuning.md) | hyperparameter search → validation → launching the final run |
| [Analysis and data reuse](docs/analysis.md) | the HTML report, DataFrames, ghost pools, distillation, datasets |
| [`notebooks/PPO.ipynb`](notebooks/PPO.ipynb) | a notebook walkthrough of the PPO code, and plotting runs |

### Run it on the server

| Guide | What you'll learn |
|---|---|
| [Server setup and operations](deploy/README.md) | one-time GPU server setup, day-to-day commands, what happens when things fail, troubleshooting |
| [Remote access](docs/remote-access.md) | SSH keys, the `ssh sas` alias, dashboard tunnels, from Windows or macOS |

### Reference

| Page | What's there |
|---|---|
| [Command cheat sheet](docs/commands.md) | every command, where it runs (laptop / server), and what it does |
| [Metrics reference](docs/metrics.md) | every logged metric: exact definition, unit, what it averages over, opponent, source line |
| `make help` (on the server) | every Makefile target |
| `python -m agents.ppo.run --help` | every training flag |
| [`agents/ppo/config.py`](agents/ppo/config.py) | every training setting (groups `run`, `ppo`, `selfplay`, `eval`, `env`, `pbt`, `dqn`), with comments |
| [`configs/`](configs/) | experiment files in YAML (`--config`): shared `base.yaml`, `experiments/`, `tune/` search spaces, `sweeps/` fixed variants × seeds, `pbt/` population-based training ([docs/training.md](docs/training.md#configuration)) |
| [`sap/config.py`](sap/config.py) | every game balance constant |

## Repo layout

| Path | What's there |
|---|---|
| `main.py` | starts the terminal game |
| `sap/` | the game engine: rules, shop, team, battle, pets, abilities, food, ghosts. Pet data in `sap/data/pets.csv`; the pinned wiki reference for parity tests in `sap/data/reference/` |
| `sap/env/` | the Gymnasium environment `SuperAutoStrat-v0` |
| `agents/ppo/` | the PPO agent: `config.py`, `train.py`, `experiments.py`, and the subpackages `core/` (network, rollout, losses…), `selfplay/`, `evaluation/` (evaluate, benchmark, ratings, league, validate), `analysis/` (report, datasets, distill, expert iteration), `cli/` (run, tune, sweep, watch, replay). `python -m agents.ppo.<name>` works for every command. Its `__init__.py` lists every module |
| `agents/dqn/` | an optional value-based baseline, a masked n-step double DQN that shares PPO's env, opponents and evaluation: `python -m agents.dqn.run` ([docs/training.md](docs/training.md#the-masked-dqn-baseline)) |
| `configs/` | YAML experiment configs: `base.yaml`, `experiments/*.yaml` (`CONFIG` in `.env`), `tune/*.yaml` (fixed settings + search space), `sweeps/*.yaml` (fixed settings + variants and seeds) |
| `scripts/` | `capacity_report.py` (plots of the network-size sweep), `build_system_docs.py` (`make system-docs`) |
| `benchmarks/` | frozen benchmark ghost pools that runs are ranked against (`eval.benchmark`), with their engine version and contents ([benchmarks/README.md](benchmarks/README.md)) |
| `agents/baselines/` | scripted reference players (`greedy`, `stacker`, `buy_one`, and `search`, which plans each turn with simulated battles) and their CLI, `python -m agents.baselines.play` ([docs/training.md](docs/training.md#scripted-baseline-bots)) |
| `notebooks/` | `PPO.ipynb`, the walkthrough of the PPO code and plotting runs |
| `tests/` | the pytest suite, run by CI on every push (`.github/workflows/ci.yml`): `tests/engine/`, `tests/env/`, `tests/agent/`, and `tests/parity/`, which checks the engine against the real game's Turtle Pack ([docs/fidelity.md](docs/fidelity.md#parity-tests)) |
| `docs/` | the guides listed above |
| `deploy/` | server setup guide and the `check-host.sh` preflight script |
| `Dockerfile`, `compose.yaml`, `Makefile`, `.env.example` | the server stack |
| `pyproject.toml`, `uv.lock`, `requirements.txt` | pinned dependencies |
| `runs/` | everything training writes (not committed): one folder per run, plus `optuna.db` |

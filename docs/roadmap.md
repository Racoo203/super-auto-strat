# Roadmap

Where the project is going, in three horizons. Each item is one branch and one pull request. Its
full brief is in `docs/plans/`, and [plans/pr-plan.md](plans/pr-plan.md) holds the dependency
order and the checklist. Tick items there, not here.

## Now: make the engine trustworthy

The engine must match the real Turtle Pack before any new long training run. Otherwise the agent
learns rules that don't exist ([fidelity.md](fidelity.md)).

All engine fidelity branches are merged (see "Already done"). New deviations go in
[fidelity.md](fidelity.md) first.

## Next: measure strength properly

Measure strength with fixed, reproducible yardsticks. The benchmark objective, the ratings
league and the YAML configs are done (see "Already done").

## Later: scale the training

Population-based training is done (see "Already done"). Every branch of the PR plan is merged;
new work starts with a new brief in `docs/plans/`.

## Already done

The documentation pages on the project's state ([metrics.md](metrics.md), [fidelity.md](fidelity.md), this
roadmap, and the [decision records](decisions/README.md)): branch `docs/state-pages`.

The engine version stamp: checkpoints, ghost pools and Optuna trials record `ENGINE_VERSION` and a
fingerprint of the game data, and training refuses to mix engines unless `--allow-engine-mismatch`
([architecture.md](architecture.md#engine-version)): branch
[`engine/version-stamp`](plans/engine-version-stamp.md).

The parity reference: the wiki's Turtle Pack pinned in `sap/data/reference/` (2026-12) and
`tests/parity/`, which measures every pet's stats, trigger and per-level ability numbers and the
food pool per tier against it. Each gap is a strict xfail, listed in
[fidelity.md](fidelity.md#parity-tests): branch
[`engine/parity-reference`](plans/engine-parity-reference.md).

The Turtle Pack fidelity fixes: Sloth is a rare spawn, Bread replaces Lime and Pancakes, a life
comes back at round 3, Garlic's floor is 2, Giraffe and Penguin act at the start of turn, and 22
pets' stats and abilities match the wiki. The parity suite has no xfails left; `ENGINE_VERSION` is
2, so older checkpoints and ghost pools don't load: branch
[`engine/turtle-fidelity`](plans/engine-turtle-fidelity.md).

The level-up reward: a level-up in the shop puts two linked pets of the next tier at the left of
the shop, and buying one removes the other (the wiki's rule, instead of the blocking pick the
branch brief first described); combining two level-2 pets earns no reward. The action table is
unchanged, but the observation gains a linked flag per pet, and `ENGINE_VERSION` is 3, so older
checkpoints and ghost pools don't load: branch
[`engine/level-up-choice`](plans/engine-level-up-choice.md).

The scripted baseline bots: `greedy`, `stacker` and `buy_one` in `agents/baselines/` are fixed
reference players. `play_episode` accepts them in place of a network. `python -m agents.baselines.play`
reports their win rates against random teams and can save their teams as a ghost pool
([training.md](training.md#scripted-baseline-bots)): branch
[`eval/scripted-bots`](plans/eval-scripted-bots.md).

The benchmark objective: `benchmarks/bench-v1.jsonl` is a frozen pool of the scripted bots' teams
(500 games each), and `eval.benchmark` makes the game win rate against it (`eval/bench/win_rate`) the
objective that Optuna and `best.pt` follow. The battle win rate against random teams stays as a
logged sanity floor. Benchmarks are never edited, and training refuses one from another engine
([ADR 0002](decisions/0002-objective.md), [benchmarks/README.md](../benchmarks/README.md)): branch
[`eval/benchmark-objective`](plans/eval-benchmark-objective.md).

The ratings league: `python -m agents.ppo.league` plays checkpoints and bots against each other's
ghosts, in both directions and on fixed seeds, with Swiss scheduling. It writes Bradley–Terry Elo
ratings anchored to `greedy` = 1000, with bootstrap intervals, plus TrueSkill and a win-rate
matrix. A league holds one engine version only ([metrics.md](metrics.md#ratings-league)): branch
[`eval/ratings-league`](plans/eval-ratings-league.md).

The YAML experiment configs: the flat `PPOConfig` is an `ExperimentConfig` of five groups (`run`,
`ppo`, `selfplay`, `eval`, `env`), and experiments are YAML files under `configs/` layered with
OmegaConf (dataclass defaults < `defaults:` files < the experiment file < `--from-trial` <
`group.key=value` overrides). `run.py`, `tune.py` and `validate.py` take `--config`; the tuning
search space is `configs/tune/ppo-core.yaml`; a run saves `config.yaml` and `--resume` refuses a
changed config unless `--force`. Old checkpoints and run dirs still load through the flat field
names ([training.md](training.md#configuration)): branch
[`config/omegaconf-yaml`](plans/config-omegaconf-yaml.md).

The package layout: `agents/ppo/` is split into `core/`, `selfplay/`, `evaluation/`, `analysis/`
and `cli/`, with `config.py`, `train.py` and `experiments.py` at the top. Files moved with their
history and nothing else changed: every `python -m agents.ppo.<name>` command still runs through a
thin entry point, and `agents.ppo` keeps its exports. The notebook is `notebooks/PPO.ipynb`, and
the tests sit in `tests/engine/`, `tests/env/`, `tests/agent/` and `tests/parity/`
([architecture.md](architecture.md#layer-3-the-ppo-agent-agentsppo)): branch
[`refactor/package-layout`](plans/refactor-package-layout.md).

Prioritised fictitious self-play: `selfplay.sampling: pfsp` draws each policy's ghosts by source,
weighted by `(1 − win rate)^pfsp_power`, from a running win rate per (policy, source, round bucket)
that is updated after every rollout and saved as `ghosts/pfsp.json`. `uniform` stays the default
and draws exactly as before. `ghosts/pfsp_entropy` logs how spread out the sampling is
([architecture.md](architecture.md#self-play-with-ghosts)): branch
[`selfplay/pfsp`](plans/selfplay-pfsp.md).

Population-based training: with `pbt.enabled` the policies of a multi-policy run are a population,
each with its own `lr`, `entropy_coef`, `clip_eps`, `gae_lambda` and `ghost_history_prob`. Every
`pbt.interval` updates they are scored by benchmark win rate plus in-population TrueSkill, and the
bottom quarter copies a top member and perturbs its genes. An optional exploiter trains against
the leader. Steps go to `pbt.jsonl` and `pbt/*`, members are saved in the checkpoints and restored
on `--resume`; `configs/pbt/pbt-4.yaml` runs four members ([training.md](training.md#population-based-training),
[ADR 0004](decisions/0004-pbt.md)): branch [`train/pbt`](plans/train-pbt.md).

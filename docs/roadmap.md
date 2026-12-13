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

The turn-search bot: `search` in `agents/baselines/` plans each shop turn by beam search on copies of
the game and keeps the end team that wins the most simulated battles against ghosts. It is the
strongest non-learning reference, plays in the league as `bot:search`, is a teacher for `train/bc-pretrain`
(below), and is the planned one for `train/expert-iteration`
([training.md](training.md#the-turn-search-bot)): branch
[`eval/turn-search-bot`](plans/eval-turn-search-bot.md).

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

Per-round discounting: PPO discounts once per round (`ppo.gamma_mode: round`, `gamma` 0.97 per round)
instead of once per shop action, so stalling with free actions no longer pays. `max_shop_actions`
is 30, and training and evaluation log `shop_actions_per_round` and `forced_end_turn_rate`. Returns
change scale, so don't compare returns or value losses across it; old checkpoints load as `step`
([ADR 0005](decisions/0005-round-discount.md)): branch
[`env/round-discount`](plans/env-round-discount.md).

The policy-gradient baselines: `ppo.algo` is `ppo` (default), `reinforce` or `a2c`. The last two take
one unclipped step on the whole batch per update, and everything else is shared with PPO. The
experiment files `reinforce.yaml` and `a2c.yaml` match the PPO baseline. The 3-seed comparison
itself is still to be run on the server
([training.md](training.md#is-ppo-worth-it-the-policy-gradient-baselines)): branch
[`train/vanilla-pg-baseline`](plans/train-vanilla-pg-baseline.md).

The system explorer: [`docs/system/index.html`](system/index.html) is one self-contained page that
maps the system. It covers the system map, a steppable round, the action grid with legality rules,
the observation strip, the training loop, self-play and evaluation, a searchable config table and
the decision records. `scripts/build_system_docs.py` (`make system-docs`) generates its facts from
the code into `docs/system/data.json`. CI fails when the committed files no longer match the code:
branch `docs/system-explorer`.

Network-capacity diagnostics: `diag/*` logs dormant units, effective rank, gradient norm and
parameter count; `run.arch: simba` and `run.shared_trunk` add networks to compare;
`python -m agents.ppo.sweep` trains a fixed list of variants and seeds, and
`scripts/capacity_report.py` plots `configs/sweeps/capacity.yaml`. The sweep itself still has to be
run on the server ([metrics.md](metrics.md#diag-network-capacity)): branch
[`analysis/capacity-diagnostics`](plans/analysis-capacity-diagnostics.md).

The entity encoder: `run.arch: entity` treats the observation as a set of pets and items (a transformer
over one token per slot) and reads each action's logit off the slots it names. `mlp` stays the default:
`configs/sweeps/entity.yaml` compares it with the MLP and SimBa sizes, and still has to be run on the server
([ADR 0006](decisions/0006-entity-encoder.md)): branch
[`arch/entity-encoder`](plans/arch-entity-encoder.md).

The behaviour-cloning warm start: `python -m agents.ppo.distill --teacher bot:greedy` (or `bot:search`)
clones a scripted bot into a network, with the bot labelling the student's own states and the value head
learning the bot's returns. `ppo.bc_kl_coef` then keeps PPO near that clone for its first updates, decaying
to 0. The 3-seed comparison with PPO from scratch still has to be run on the server
([training.md](training.md#behaviour-cloning-warm-start)): branch
[`train/bc-pretrain`](plans/train-bc-pretrain.md).

The masked DQN baseline: `python -m agents.dqn.run` trains an n-step double DQN with a dueling network and
illegal actions masked in the target, the dueling mean and the exploration. Env, ghosts, discounting,
evaluation and checkpoints are PPO's, so its ratings are comparable. It is to be run only if the
policy-gradient comparison shows the on-policy family stalling, which is not established yet; no run has been
done ([training.md](training.md#the-masked-dqn-baseline)): branch
[`train/masked-dqn-baseline`](plans/train-masked-dqn-baseline.md).

Expert iteration: `python -m agents.ppo.expert` guides the turn-search bot with the current network (its policy
ranks the beam, its value head helps score the end teams), trains the network on the search's actions and game
outcomes, and repeats until the search no longer beats the raw policy. It is to be run only once
`bot:search` clearly beats PPO in the league, which has not been checked yet; no run has been done
([training.md](training.md#expert-iteration)): branch
[`train/expert-iteration`](plans/train-expert-iteration.md).

The tuning objective: tuning trials are ranked by battles won against the benchmark, averaged over their last 3
evals, and play only benchmark games (`eval.objective`, `eval.benchmark_only`). A study refuses trials scored
another way. The study itself still has to be run on the server
([ADR 0007](decisions/0007-tuning-objective.md), [tuning.md](tuning.md)): branch
[`train/tuning-objective`](plans/train-tuning-objective.md).

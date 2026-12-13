# Glossary

[← Documentation home](../README.md#documentation)

The words this project uses, in plain terms. Grouped by topic, alphabetical within each group.

## The game

| Term | Meaning |
|---|---|
| **Ability** | what a pet does when something happens (a *trigger*), e.g. "Faint → give a friend +1/+1". Code: `sap/abilities.py` |
| **Combine / stack** | merging two copies of the same pet into one stronger pet with more xp |
| **Freeze** | marking a shop slot so it survives rerolls and the next round |
| **Ghost** | a saved copy of a team someone built at a given round, used as an opponent later. Code: `sap/ghosts.py` |
| **Pack** | the set of pets and food in play. This repo uses the Turtle Pack |
| **Perk** | a held effect from food (Honey, Garlic, Melon…). A pet holds one at a time |
| **Round** | one store visit plus one fight |
| **Tier** | a pet's or food's power band (1–6). Higher tiers unlock as rounds go by |
| **Trigger** | the moment an ability reacts to: faint, hurt, buy, sell, start of battle, end of turn… |

## The environment

| Term | Meaning |
|---|---|
| **Action** | one of 132 numbered shop moves (buy pet 2 into slot 0, reroll, end turn…) |
| **Action mask** | a true/false list saying which of the 132 actions are legal right now |
| **Episode** | one whole game, from the first shop to victory, defeat or truncation |
| **Observation** | the game state as 1176 numbers, which is what the network sees |
| **Step** | one action. A round is many steps (shop actions) ending with *end turn* |

## Training (PPO)

| Term | Meaning |
|---|---|
| **Advantage / GAE** | how much better an action turned out than the network expected. GAE is the formula used to estimate it |
| **Checkpoint** | saved network weights (`.pt`). `latest.pt` is the newest, `best.pt` has the best eval score |
| **DQN** | Deep Q-Network: learns the value of every action from replayed games instead of a policy from fresh ones. The baseline in `agents/dqn/` |
| **Entropy** | how spread out the policy's choices are. High means it is still exploring |
| **Eval (evaluation)** | every 25 updates, 200 games on fixed seeds against random teams and, with `eval.benchmark` set, 200 against the benchmark. The benchmark games are the yardstick used to compare runs |
| **Benchmark** | a frozen ghost pool built once from fixed players (scripted bots, optionally checkpoints) and never edited: `benchmarks/*.jsonl`. Valid for one engine version |
| **Objective** | the single number a run is judged by: its best `eval/bench/win_rate` (games won against the benchmark), or `eval/battle_win_rate` when no benchmark is set. Tuning trials: `eval/bench/battle_win_rate`, averaged over the last 3 evals |
| **Expert iteration** | training a network to imitate a search that the network itself guides, and repeating with the better network: `python -m agents.ppo.expert` |
| **Policy** | the network's way of choosing actions. With `n_policies > 1`, several separate networks train at once |
| **PPO** | Proximal Policy Optimization, the RL algorithm used here. Written from scratch in `agents/ppo/` |
| **Replay buffer** | DQN's store of past steps, sampled at random for its gradient steps. Not to be confused with a *replay*, a recorded eval game |
| **Rollout** | the batch of experience collected before one update: every env plays 128 steps |
| **Run** | one training job, with its own folder `runs/<name>/`. Same name + `--resume` continues it |
| **Seat** | one of the parallel environments. Each seat plays its own game, driven by one policy |
| **Self-play** | training against ghosts of the agent's own earlier teams, not against fixed opponents |
| **Update** | one cycle of rollout → learn. A run is `n_updates` of these (e.g. 5000) |
| **V(s) / value** | the network's guess of how much reward is still to come from the current state |

## Experiment tracking

| Term | Meaning |
|---|---|
| **Optuna** | the library that records every run (and runs the hyperparameter search) in `runs/optuna.db` |
| **Pruning** | stopping a tuning trial early because it is doing worse than the others at the same point |
| **Replay** | a recorded eval game, with every decision, saved under `runs/<run>/replays/` |
| **Study** | a named group of trials: `ppo` (normal runs), `ppo-tune` (search), `ppo-validate` (seeded reruns), `ppo-sweep` (sweeps), `distill`, `dqn`, `expert` |
| **Trial** | one entry in a study. Each launch of a run is a new trial, so a restarted run has several |
| **TensorBoard** | the dashboard that plots the per-update metrics of every run |

## Infrastructure

| Term | Meaning |
|---|---|
| **`<repo-dir>`** | wherever the repo is cloned on the server, e.g. `~/super-auto-strat` |
| **`sas`** | the SSH alias for the server, set up in [remote-access.md](remote-access.md) |
| **Laptop / server** | your own machine, and the GPU machine that trains. Commands in the docs say which one they run on |
| **Server shell** | a shell inside the training image on the server, opened with `make shell` |
| **Smoke test** | a 2-update training run that checks everything works end to end (`make smoke`, and in CI) |
| **Tunnel** | the SSH port forward that shows the server's dashboards at `localhost:6006` and `localhost:8080` on the laptop |

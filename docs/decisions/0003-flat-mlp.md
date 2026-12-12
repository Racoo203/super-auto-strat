# 0003. A flat observation vector and a shared-trunk MLP actor-critic

Status: Accepted

## Context

The policy needs a state encoding and a network that PPO can train from scratch on one GPU. The
action space is a fixed `Discrete` table with a legality mask (`sap/env/sap_env.py:67`,
`sap/env/masking.py:70`). The game state is small and bounded: a few globals, `TEAM_SIZE` team
slots, and fixed numbers of shop pet and item slots.

## Decision

- **Observation:** one flat `float32` vector (`sap/env/observation.py:1`–`11`): globals, then a
  fixed-size block per team slot, shop pet slot and shop item slot. Pet blocks hold a species
  one-hot, stats, level, xp, tier, a perk one-hot, frozen and linked. Its size is `OBS_SIZE`
  (`sap/env/observation.py:32`).
- **Network:** `ActorCritic`, a ReLU MLP trunk (default `(2048, 1024, 512)`) shared by a policy
  head (logits) and a value head V(s) (`agents/ppo/core/network.py:1`, `:24`–`52`).
- **Masking:** illegal actions get logit `-1e9` before the softmax, not `-inf`, which would give
  NaN entropy. The masked `Categorical(logits=...)` gives stable log-probs, and the same
  distribution is rebuilt during the update (`agents/ppo/core/network.py:4`–`12`, `:21`).
- **Extensibility:** architectures are chosen by `run.arch` (`RunConfig.arch`) through the `ARCHS` registry,
  which had only `"mlp"` when this was decided (`agents/ppo/core/network.py:185`).
- **Added in `analysis/capacity-diagnostics`:** `"simba"`, residual blocks with LayerNorm and
  running observation normalisation (`agents/ppo/core/network.py:127`), and
  `run.shared_trunk=false`, which gives V(s) its own trunk. The default stays the shared MLP until
  the capacity sweep ([training.md](../training.md#sweeps)) says otherwise.
- **Added in `arch/entity-encoder`:** `"entity"`, a transformer over the pets and items. It would replace
  this decision if it wins its comparison, which is pending ([0006](0006-entity-encoder.md)).

## Consequences

- Simple, fast, and easy to export or distil.
- The network does not know that team slots are interchangeable, or that the same species in a
  different slot is the same pet. It must learn each slot separately, which costs samples.
  `run.arch=entity` ([0006](0006-entity-encoder.md)) is the attention encoder that addresses this.
- The observation and action sizes depend on the pet, item and perk lists. Any change to them (for
  example `engine/turtle-fidelity` adding Bread or removing Lime) changes the input size, and old
  checkpoints stop loading.

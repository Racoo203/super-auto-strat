# 0006. An entity encoder with pointer-style action logits

Status: Proposed (branch `arch/entity-encoder`). The network is in the code as `run.arch=entity`; the
comparison that decides whether it becomes the default is pending. Until then
[0003](0003-flat-mlp.md) stands and `mlp` stays the default.

## Context

The MLP reads the game as one flat vector ([0003](0003-flat-mlp.md)). It has separate weights for every
slot, so it learns "a level 2 Fish" once per team and shop position, and its 132 action logits are
unrelated outputs: that `buy_pet(2, 1)` is about shop pet 2 and team pet 1 has to be learned too.
The observation is already a list of blocks (`observation_layout`, `sap/env/observation.py:67`), and
the action table already names slots (`ACTIONS`, `sap/env/actions.py:25`), so the network can use both.

## Decision

`EntityActorCritic` (`agents/ppo/core/network.py:153`), built from `agents/ppo/core/entity.py`:

- **Tokens** (`EntityEncoder`, `agents/ppo/core/entity.py:91`): one per team slot, shop pet slot and
  shop item slot (5 + 7 + 6), plus one for the globals. Team and shop pets share one MLP; items and
  globals have their own. Each slot adds a learned position embedding, and pets add a team or shop
  embedding. Block sizes and offsets come from `observation_layout()`.
- **Encoder:** pre-norm transformer layers over the 19 tokens, 4 heads. `run.hidden` is the width,
  once per layer: `[128, 128]` is the reference size. Empty slots stay in as tokens: a free slot is
  information. The globals token comes out as the pooled embedding of the state.
- **Action logits** (`PointerHead`, `agents/ppo/core/entity.py:182`), read off the tokens an action names
  (`OPERANDS`, `agents/ppo/core/entity.py:46`) and put back in `ACTIONS` order:

  | Actions | Input of the score |
  |---|---|
  | `buy_pet(s, t)`, `buy_item(i, t)`, `combine(a, b)`, `move(a, b)` | an MLP on the ordered pair of tokens |
  | `buy_pet(s, None)` (into a free slot) | an MLP on the shop pet and the pooled embedding |
  | `sell(t)`, `freeze_pet(s)`, `freeze_item(i)` | a linear layer on that slot's token |
  | `reroll`, `end_turn` | a linear layer on the pooled embedding |

- **Value:** a linear layer on the pooled embedding. `run.shared_trunk=false` gives it its own encoder.
- **No dropout, and no difference between train and eval mode.** PPO compares log-probs of the same
  states across the rollout and the update. For the same reason it doesn't use
  `nn.TransformerEncoderLayer`, which has a separate eval-mode path.
- The output layers start near 0, so the first policy is close to uniform over the legal actions.
- Masking, sampling, checkpoints, distillation and PBT are the shared `ActorCritic` code.

## Comparison (pending)

Not run yet: it needs the GPU server. There are no results to report.

- **Runs:** `configs/sweeps/entity.yaml`: the entity network (128, 2 layers) and the eight sizes of the
  capacity sweep, 3 seeds each, 1,024,000 env steps per run, all other settings equal.
  If the capacity sweep has already picked a size, run only that one:
  `python -m agents.ppo.sweep --config configs/sweeps/entity.yaml --only entity-128x2 <variant>`.
- **Measure:** benchmark game win rate (`eval/bench/win_rate`, [0002](0002-objective.md)), the mean of
  each run's last 3 evals, then mean and standard deviation over seeds.
  `python scripts/capacity_report.py --config configs/sweeps/entity.yaml` (with the same `--only`) writes the
  table and the plots, with training time next to env steps.
- **Rule:** the entity network becomes the default, and this record supersedes 0003, if it beats the best
  size by more than the spread over seeds. If it only wins per env step and loses per hour of
  training, record that here and decide on what the final run is limited by.
- **Before blaming the network,** compare `loss/approx_kl` across variants: all share one learning
  rate ([metrics.md](../metrics.md#reading-them-too-small-too-big-or-losing-plasticity)).

## Consequences

- What is learned about a pet, or about buying onto a teammate, is shared by every slot. Without the
  position embeddings the network is exactly equivariant: shuffling slots shuffles their logits
  (`tests/agent/test_entity.py`). Position still matters in battle, so the embeddings stay.
- 630,283 parameters at `[128, 128]`, against 5,101,701 for the default MLP, but more arithmetic, since
  every layer runs on 19 tokens: on one CPU thread a 256-sample forward and backward pass took about
  4 times as long as the default MLP's. Not measured on the GPU.
- The network only fits SapEnv's observations and actions, and refuses other sizes. A new action kind
  needs a line in `OPERANDS`; a new observation block needs a token.
- Existing `mlp` and `simba` checkpoints load as before. To move what one of them learned into an entity
  network, distil it ([analysis.md](../analysis.md#a-new-architecture-distillation)).

# Architecture decision records

Short records of design decisions that shape the project: the context, what was decided, and what
it costs. They were reconstructed from the code and its docstrings when this folder was created
(branch `docs/state-pages`). New decisions get the next number. A decision that is replaced keeps
its file, with its status set to "Superseded by NNNN".

| # | Decision | Status |
|---|---|---|
| [0001](0001-ghost-self-play.md) | Self-play through asynchronous ghost opponents | Accepted |
| [0002](0002-objective.md) | The objective is the game win rate against a fixed benchmark | Accepted (revised in `eval/benchmark-objective`; before, the battle win rate vs random teams) |
| [0003](0003-flat-mlp.md) | A flat observation vector and a shared-trunk MLP actor-critic | Accepted |
| [0004](0004-pbt.md) | Population-based training over the multi-policy run | Accepted (`train/pbt`) |
| [0005](0005-round-discount.md) | Discount once per round, not once per shop action | Accepted (`env/round-discount`) |
| [0006](0006-entity-encoder.md) | An entity encoder with pointer-style action logits | Proposed (`arch/entity-encoder`): comparison pending, doesn't supersede 0003 yet |
| [0007](0007-tuning-objective.md) | Tuning ranks trials by battles won, averaged over the last evals | Accepted (`train/tuning-objective`); refines 0002 for tuning |

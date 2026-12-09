## 10. Package layout — `refactor/package-layout`

Depends on: 9. Merge only when no other branch is open.

```text
Pure move, no behaviour change. Merge this when no other branch is open.
Reorganise agents/ppo/ into: core/ (network, buffer, advantages, losses, rollout, policies), selfplay/ (selfplay glue, league/PFSP code), evaluation/ (evaluate, validate, benchmark, ratings, league), analysis/ (analysis, report, datasets, distill), cli/ (run, tune, watch, replay and other entry points). Keep train.py and config.py at agents/ppo/.
Keep every documented command working: python -m agents.ppo.run, .tune, .validate, .watch, .replay, .report, .distill, .datasets must still run, via thin modules or re-exports. Keep agents/ppo/__init__.py exports.
Move PPO.ipynb to notebooks/. Mirror tests into tests/engine, tests/env, tests/agent, tests/parity.
Use git mv so history follows. Update every path in README.md, docs/ and the Makefile. Run the full test suite and every CLI's --help.
```

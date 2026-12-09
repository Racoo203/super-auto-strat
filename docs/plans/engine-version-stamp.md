## 2. Engine version stamp — `engine/version-stamp`

Depends on: nothing.

```text
In this repo (sap/ = game engine, agents/ppo/ = PPO), checkpoints and ghost pools from different rule sets can currently be mixed silently. Add an engine version:
1. sap/version.py with ENGINE_VERSION (start at 1) and engine_fingerprint(): a short hash of sap/data/pets.csv, the ITEM_POOL and PERKS definitions, and the constants in sap/config.py.
2. Write both into GhostPool.save headers (sap/ghosts.py), into save_checkpoint (agents/ppo/checkpoints.py) and as Optuna user attrs in agents/ppo/experiments.py.
3. GhostPool.load / import_frozen and load_weights / --init-from / --resume: if the stored fingerprint differs from the current one, raise a clear error unless allow_engine_mismatch=True (add a --allow-engine-mismatch flag to run.py). Files without a version load with a warning.
4. Tests in tests/test_ghosts.py and tests/test_ppo.py for match, mismatch and missing.
Document the rule in docs/architecture.md and docs/fidelity.md: any change to pets.csv, items, perks or sap/config.py needs an ENGINE_VERSION bump.
```

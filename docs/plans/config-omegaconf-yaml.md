## 9. YAML experiment configs — `config/omegaconf-yaml`

Depends on: 7.

```text
Move this repo's experiment configuration to YAML with OmegaConf (not Hydra).
1. Split agents/ppo/config.py PPOConfig into dataclasses RunConfig, PPOParams, SelfPlayConfig, EvalConfig, EnvConfig (EnvConfig = SapEnv kwargs: rewards, invalid_action_penalty, max_shop_actions, max_rounds) inside an ExperimentConfig. Add ExperimentConfig.from_flat() so old checkpoints' flat cfg dicts still load.
2. run.py: --config path.yaml plus key=value overrides. Precedence: dataclass defaults < files in the YAML's defaults: list < the experiment file < --from-trial < CLI overrides. Keep --name, --resume, --from-trial, --allow-engine-mismatch. Drop the other per-field flags after mapping each one in docs/training.md.
3. Pass EnvConfig through to make_vec_env and evaluate (train() already takes env_kwargs).
4. Save the resolved config to runs/<name>/config.yaml. On --resume, diff against it and refuse on mismatch unless --force.
5. configs/base.yaml, configs/experiments/baseline-selfplay.yaml, configs/tune/ppo-core.yaml (move the search space from tune.py:suggest_config into YAML). tune.py and validate.py take --config too.
6. Update compose.yaml, Makefile and .env.example so the server uses CONFIG=configs/experiments/<x>.yaml.
Tests for precedence, resume mismatch and loading an old flat checkpoint.
```

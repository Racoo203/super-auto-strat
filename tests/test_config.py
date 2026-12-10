"""Experiment configuration (agents/ppo/config.py): the grouped dataclasses, the old flat format,
and the env settings reaching every SapEnv a run creates."""

from dataclasses import fields

import pytest

torch = pytest.importorskip("torch")

from agents.ppo import ExperimentConfig, load_checkpoint, save_checkpoint, train  # noqa: E402
from agents.ppo.config import FLAT_KEYS, GROUPS  # noqa: E402
from tests.test_tracking import tiny_cfg, tiny_model  # noqa: E402


# --- groups and the flat format ------------------------------------------------------
def test_flat_keys_cover_every_field_exactly_once():
    paths = {f"{g}.{f.name}" for g, klass in GROUPS.items() for f in fields(klass)}
    assert sorted(FLAT_KEYS.values()) == sorted(paths)  # every leaf, none twice


def test_flat_and_nested_round_trip():
    cfg = ExperimentConfig.from_flat(lr=1e-4, eval_every=7, hidden=[32, 16], ghosts_from=["a"], max_rounds=12)
    assert (cfg.ppo.lr, cfg.eval.every, cfg.run.hidden, cfg.selfplay.ghosts_from, cfg.env.max_rounds) == (
        1e-4, 7, (32, 16), ("a",), 12)
    assert ExperimentConfig.from_flat(cfg.to_flat()) == cfg
    assert ExperimentConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.with_flat(n_updates=3).run.n_updates == 3 and cfg.run.n_updates == ExperimentConfig().run.n_updates
    with pytest.raises(TypeError):
        cfg.with_flat(not_a_field=1)


def test_an_old_flat_cfg_dict_loads_and_ignores_removed_fields():
    old = {"lr": 3e-4, "n_envs": 4, "eval_every": 10, "benchmark": "b.jsonl", "hidden": [64], "gone_field": 1}
    cfg = ExperimentConfig.from_dict(old)
    assert (cfg.ppo.lr, cfg.run.n_envs, cfg.eval.every, cfg.eval.benchmark, cfg.run.hidden) == (
        3e-4, 4, 10, "b.jsonl", (64,))
    assert cfg.env == ExperimentConfig().env  # not in old files: SapEnv's defaults


def test_an_old_flat_checkpoint_loads(tmp_path):
    path = save_checkpoint(tmp_path / "c.pt", tiny_model(), None, ExperimentConfig.from_flat(hidden=(16,)), update=0)
    ckpt = torch.load(path, weights_only=False)
    ckpt["cfg"] = {"lr": 1e-3, "hidden": [16], "n_policies": 2}  # what checkpoints held before the split
    torch.save(ckpt, path)
    _, cfg, _ = load_checkpoint(path, device="cpu")
    assert (cfg.ppo.lr, cfg.run.hidden, cfg.selfplay.n_policies) == (1e-3, (16,), 2)


# --- EnvConfig reaches every env ------------------------------------------------------
def test_env_config_reaches_training_and_evaluation_envs(tmp_path, monkeypatch):
    import importlib

    train_mod = importlib.import_module("agents.ppo.train")  # `agents.ppo.train` the attribute is the function
    seen = []
    real_vec, real_eval = train_mod.make_vec_env, train_mod.evaluate

    def vec(*a, **kw):
        seen.append(("train", kw))
        return real_vec(*a, **kw)

    def ev(*a, env_kwargs=None, **kw):
        seen.append(("eval", env_kwargs))
        return real_eval(*a, env_kwargs=env_kwargs, **kw)

    monkeypatch.setattr(train_mod, "make_vec_env", vec)
    monkeypatch.setattr(train_mod, "evaluate", ev)
    cfg = tiny_cfg(tmp_path, n_updates=1, eval_every=1, max_rounds=5, win_reward=2.0)
    train(cfg, "env", log_fn=None, env_kwargs={"draw_reward": 0.5})
    kinds = {k for k, _ in seen}
    assert kinds == {"train", "eval"}
    for _, kw in seen:
        assert kw["max_rounds"] == 5 and kw["win_reward"] == 2.0 and kw["draw_reward"] == 0.5

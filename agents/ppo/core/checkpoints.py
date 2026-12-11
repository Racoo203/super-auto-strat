"""Save / load training checkpoints: model + optimizer + config + where training was.

Every checkpoint carries the engine stamp (sap/version.py). load_weights checks it; load_checkpoint
doesn't (it's for inspecting and watching old checkpoints)."""

from pathlib import Path

import torch

from sap.version import check_engine, engine_stamp

from ..config import ExperimentConfig, get_device
from .network import ActorCritic, build_model


def save_checkpoint(path: str | Path, model: ActorCritic, optimizer, cfg: ExperimentConfig, update: int, **extra) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_states, n_actions = model_shape(model)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "cfg": cfg.to_dict(),
            "update": update,
            "n_states": n_states,
            "n_actions": n_actions,
            **extra,
            **engine_stamp(),
        },
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)  # atomic: a crash mid-save never leaves a broken file
    return path


def load_checkpoint(path: str | Path, device=None) -> tuple[ActorCritic, ExperimentConfig, dict]:
    """Rebuild the model from a checkpoint. Returns (model, cfg, raw checkpoint dict)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ExperimentConfig.from_dict(ckpt["cfg"])  # old checkpoints: a flat PPOConfig dict
    model = build_model(cfg, ckpt["n_states"], ckpt["n_actions"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt


def load_weights(path: str | Path, models, device=None, allow_engine_mismatch: bool = False) -> dict:
    """Warm start (run.init_from): copy a checkpoint's weights into each model in `models`. Only the
    weights: optimizer state and the update counter are not carried over. Returns the checkpoint.
    Raises sap.version.EngineMismatchError if it was trained under a different engine, unless
    allow_engine_mismatch=True (see sap.version.check_engine)."""
    device = device or get_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    check_engine(ckpt, path, allow_engine_mismatch)
    for m in models:
        n_states, n_actions = model_shape(m)
        if (n_states, n_actions) != (ckpt["n_states"], ckpt["n_actions"]):
            raise ValueError(
                f"{path} has obs/actions {ckpt['n_states']}/{ckpt['n_actions']}, the model "
                f"{n_states}/{n_actions}: the observation or action space changed since it was saved"
            )
        try:
            m.load_state_dict(ckpt["model"])
        except RuntimeError as e:
            raise ValueError(
                f"{path} doesn't fit this network (arch/hidden differ?). To move knowledge into a "
                f"different architecture, distill it: python -m agents.ppo.distill --teacher {path}"
            ) from e
    return ckpt


def model_shape(model) -> tuple[int, int]:
    """(n_states, n_actions) of a network: its first and its policy head's Linear layers."""
    if isinstance(model, ActorCritic):
        return model.trunk[0].in_features, model.policy_head.out_features
    return int(model.n_states), int(model.n_actions)  # other archs must expose these


def prune_checkpoints(ckpt_dir: str | Path, keep: int = 3, stem_prefix: str = "update_") -> None:
    """Delete numbered checkpoints (e.g. update_0049.pt) beyond the newest `keep`, per policy
    suffix (update_0049.pt vs update_0049_p1.pt are pruned separately). latest.pt / best.pt use a
    different prefix and are never touched. keep <= 0 keeps everything (no-op)."""
    if keep <= 0:
        return
    ckpt_dir = Path(ckpt_dir)
    by_suffix: dict[str, list[Path]] = {}
    for p in sorted(ckpt_dir.glob(f"{stem_prefix}*.pt")):
        suffix = p.stem[len(stem_prefix) + 4:]  # "update_0049_p1" -> "_p1"; "update_0049" -> ""
        by_suffix.setdefault(suffix, []).append(p)
    for paths in by_suffix.values():
        for old in paths[:-keep]:
            old.unlink(missing_ok=True)

"""The "run pi_old in N envs for T steps" part of PPO."""

import numpy as np
import torch

from ..config import GAMMA_MODES
from .buffer import RolloutBuffer
from .network import ActorCritic
from .policies import PolicySet
from .tracking import EpisodeTracker


def round_ends(info: dict, n_envs: int) -> np.ndarray:
    """(N,) bool: which envs ended a round on this step (SapEnv's info["round_end"]). With SAME_STEP
    autoreset a round that ended the game reports it in info["final_info"]."""
    out = np.zeros(n_envs, dtype=bool)
    for src in (info, info.get("final_info") or {}):
        if "_round_end" in src:
            out |= np.asarray(src["_round_end"], dtype=bool) & np.asarray(src["round_end"], dtype=bool)
    return out


def step_gammas(info: dict, n_envs: int, gamma: float, gamma_mode: str) -> np.ndarray:
    """Per-env discount gamma_t for this step: gamma everywhere ("step"), or gamma where a round
    ended and 1.0 on shop actions ("round")."""
    if gamma_mode == "step":
        return np.full(n_envs, gamma, dtype=np.float32)
    if gamma_mode == "round":
        return np.where(round_ends(info, n_envs), gamma, 1.0).astype(np.float32)
    raise ValueError(f"gamma_mode must be one of {GAMMA_MODES}, got {gamma_mode!r}")


def collect_rollout(
    envs, model, buffer: RolloutBuffer, obs, mask, device, tracker: EpisodeTracker | None = None,
    *, gamma: float = 0.99, gamma_mode: str = "step",
):
    """Fill `buffer` with T steps from all N envs using the current (= old) policy.

    `model`: an ActorCritic (plays every env) or a PolicySet (env i played by seat_policy[i]).
    Each buffer column is one seat's own trajectory with its own policy's values, so GAE needs no
    change when several policies share the batch.
    `gamma`, `gamma_mode`: fill buffer.gammas for compute_gae (see step_gammas).

    Returns the obs/mask to continue from and V(s_T) for bootstrapping GAE.
    """
    if isinstance(model, ActorCritic):
        model = PolicySet.single(model, buffer.n_envs)
    buffer.reset()

    def to_t(x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=device)

    while not buffer.full:
        obs_t, mask_t = to_t(obs), to_t(mask, torch.bool)
        action, log_prob, value = model.act(obs_t, mask_t)

        obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)
        gammas = step_gammas(info, buffer.n_envs, gamma, gamma_mode)

        buffer.add(obs_t, mask_t, action, log_prob, value, to_t(reward), to_t(done), to_t(gammas))
        mask = info["action_mask"]
        if tracker is not None:
            tracker.update(reward, done, info)

    last_value = model.value(to_t(obs))
    return obs, mask, last_value

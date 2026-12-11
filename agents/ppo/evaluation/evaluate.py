"""Play full games with a policy and record every decision: evaluation, replays and live watching.

One code path (`play_episode`) is shared by
  * evaluation during training (`evaluate` -> runs/<run>/replays/update_XXXX.jsonl),
  * live watching (agents/ppo/cli/watch.py passes an `on_step` callback that prints the frame),
so what you watch live and what you replay later look the same.

A frame is shown *before* each decision: the state the agent sees, the result of its previous
action (and the battle, if that action ended the turn), and the policy overlay with the chosen
action marked '>'.
"""

import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from sap.env import SapEnv, describe_action
from sap.env.render import render_policy
from sap.ghosts import Ghost, GhostOpponent, GhostPool

from ..core.network import ActorCritic
from ..core.tracking import summarize_rounds


@dataclass
class StepRecord:
    round: int
    action: int
    label: str
    probs: list[tuple[int, float]]  # top-k (action, probability) under the masked policy
    value: float                    # V(s) before acting
    reward: float
    invalid: bool = False
    battle: dict | None = None      # {"outcome", "opponent", "log"} if this action ended the turn
    frame: str = ""                 # text frame shown before acting (empty if not recorded)
    # set on the step that ended a round (battle is not None); absent in replays saved before
    round_shop_actions: int | None = None  # shop actions taken that round
    forced_end_turn: bool = False          # the round was ended by max_shop_actions


@dataclass
class EpisodeRecord:
    seed: int | None
    steps: list[StepRecord] = field(default_factory=list)
    final_frame: str = ""
    won: bool = False
    wins: int = 0
    losses: int = 0
    draws: int = 0
    lives: int = 0
    rounds: int = 0
    ret: float = 0.0
    truncated: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodeRecord":
        steps = [StepRecord(**{**s, "probs": [tuple(p) for p in s["probs"]]}) for s in d.pop("steps")]
        return cls(steps=steps, **d)


@runtime_checkable
class Policy(Protocol):
    """A player that is not a network (e.g. a scripted bot in agents/baselines): picks one legal
    action from the env's state. `play_episode` accepts either an ActorCritic or a Policy."""

    def reset(self) -> None:
        """Called before each game."""

    def act(self, env: SapEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        """The action index to take (must be legal under `mask`)."""


@torch.no_grad()
def policy_view(model: ActorCritic, obs, mask, device, top_k: int = 5):
    """Masked action probabilities and V(s) for a single observation.

    Returns (probs (n_actions,) numpy, value float, top-k [(action, p)]).
    """
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
    dist, value = model.distribution(obs_t, mask_t)
    probs = dist.probs[0].cpu().numpy()
    top = np.argsort(-probs)[:top_k]
    return probs, float(value[0]), [(int(a), float(probs[a])) for a in top if mask[a]]


def play_episode(
    model: ActorCritic | Policy,
    env: SapEnv,
    *,
    seed: int | None = None,
    greedy: bool = False,
    device=None,
    record_frames: bool = True,
    top_k: int = 5,
    on_step: Callable[[str, StepRecord | None], None] | None = None,
    rng: np.random.Generator | None = None,
) -> EpisodeRecord:
    """Play one game to the end. `on_step(frame, step)` is called before each action is applied
    (and once more at the end with step=None, for the final frame).

    `model` is a network or a scripted `Policy`; a Policy's step records show its action with
    probability 1 and value 0."""
    is_net = isinstance(model, torch.nn.Module)
    if is_net:
        device = device or next(model.parameters()).device
        was_training = model.training
        model.eval()
    else:
        model.reset()
    rng = rng or np.random.default_rng(seed)

    obs, info = env.reset(seed=seed)
    rec = EpisodeRecord(seed=seed)
    done = False
    while not done:
        mask = info["action_mask"]
        if is_net:
            probs, value, top = policy_view(model, obs, mask, device, top_k)
            action = int(np.argmax(probs)) if greedy else int(rng.choice(len(probs), p=probs / probs.sum()))
            if action not in (a for a, _ in top):  # sampled outside the top-k: still show it
                top.append((action, float(probs[action])))
        else:
            action = int(model.act(env, obs, mask))
            value, top = 0.0, [(action, 1.0)]
        frame = ""
        if record_frames or on_step:
            frame = env.render(policy=render_policy(top, value, chosen=action))
        step = StepRecord(
            round=env.game.round, action=action, label=describe_action(action), probs=top,
            value=value, reward=0.0, frame=frame if record_frames else "",
        )
        if on_step:
            on_step(frame, step)

        obs, reward, terminated, truncated, info = env.step(action)
        step.reward = float(reward)
        step.invalid = bool(info.get("invalid_action"))
        step.battle = info.get("battle_record")
        step.round_shop_actions = info.get("round_shop_actions")
        step.forced_end_turn = bool(info.get("forced_end_turn"))
        rec.steps.append(step)
        rec.ret += float(reward)
        done = terminated or truncated
        rec.truncated = bool(truncated)

    g = env.game
    rec.won, rec.wins, rec.losses, rec.draws = g.won, g.wins, g.losses, g.draws
    rec.lives, rec.rounds = g.lives, g.round
    rec.final_frame = env.render() if (record_frames or on_step) else ""
    if on_step:
        on_step(rec.final_frame, None)
    if is_net:
        model.train(was_training)
    return rec


EVAL_SEED_OFFSET = 10_000  # eval games use fixed seeds, so evaluations are comparable over time


def evaluate(
    model: ActorCritic | Policy,
    n_episodes: int,
    *,
    seed: int = 0,
    greedy: bool = False,
    env_kwargs: dict | None = None,
    record_frames: bool = True,
) -> list[EpisodeRecord]:
    """Play `n_episodes` games on fixed seeds (seed + EVAL_SEED_OFFSET + i)."""
    env = SapEnv(render_mode="ansi", **(env_kwargs or {}))
    base = seed + EVAL_SEED_OFFSET
    return [
        play_episode(model, env, seed=base + i, greedy=greedy, record_frames=record_frames)
        for i in range(n_episodes)
    ]


def ghosts_from(
    model: ActorCritic | Policy,
    n_episodes: int,
    *,
    seed: int = 0,
    source: int = 0,
    greedy: bool = False,
    env_kwargs: dict | None = None,
    pool: GhostPool | None = None,
    frozen: bool = False,
) -> GhostPool:
    """Play `n_episodes` games with `model` (a network or a scripted `Policy`) and keep every team
    it fought with as a ghost (tagged `source`). Pass `pool` to add to an existing one.
    frozen=True keeps them all in the frozen group (never evicted), e.g. for a benchmark."""
    pool = pool if pool is not None else GhostPool()
    env = SapEnv(**(env_kwargs or {}))
    for i in range(n_episodes):
        play_episode(model, env, seed=seed + i, greedy=greedy, record_frames=False)
    pool.add([Ghost(team, rnd, source) for rnd, team in env.pop_snapshots()], random.Random(seed), frozen=frozen)
    return pool


H2H_GHOST_SEED_OFFSET = EVAL_SEED_OFFSET + 5_000  # B's ghost games use seeds seed + this + i


def h2h_ghosts(
    model_b: ActorCritic | Policy,
    n_episodes: int,
    *,
    seed: int = 0,
    greedy: bool = False,
    env_kwargs: dict | None = None,
) -> GhostPool:
    """B's ghost pool for `head_to_head`: B's `n_episodes` games on seeds seed + 15000 + i."""
    return ghosts_from(model_b, n_episodes, seed=seed + H2H_GHOST_SEED_OFFSET, source=1,
                       greedy=greedy, env_kwargs=env_kwargs)


def head_to_head(
    model_a: ActorCritic | Policy,
    model_b: ActorCritic | Policy | None,
    n_episodes: int,
    *,
    seed: int = 0,
    greedy: bool = False,
    env_kwargs: dict | None = None,
    record_frames: bool = False,
    pool: GhostPool | None = None,
) -> list[EpisodeRecord]:
    """A's games against B's ghosts: B first plays `n_episodes` games of its own (other seeds)
    to build the ghosts, then A plays `n_episodes` evaluation games against them.
    If B's games end early, A's later rounds face B's latest earlier-round teams.
    A and B are networks or scripted Policies. Pass `pool` (from `h2h_ghosts`, same seed, games
    and greedy) to reuse B's ghosts across matches; `model_b` is then not played."""
    if pool is None:
        pool = h2h_ghosts(model_b, n_episodes, seed=seed, greedy=greedy, env_kwargs=env_kwargs)
    kwargs = {**(env_kwargs or {}), "opponent_fn": GhostOpponent(pool)}
    return evaluate(model_a, n_episodes, seed=seed, greedy=greedy, env_kwargs=kwargs, record_frames=record_frames)


def summarize_records(records: list[EpisodeRecord], prefix: str = "eval/") -> dict[str, float]:
    if not records:
        return {}
    steps = [s for r in records for s in r.steps]
    battles = sum(r.wins + r.losses + r.draws for r in records)
    ends = [s for s in steps if s.round_shop_actions is not None]  # one step per round that ended
    round_stats = summarize_rounds([s.round_shop_actions for s in ends], [s.forced_end_turn for s in ends], prefix)
    return {
        f"{prefix}win_rate": float(np.mean([r.won for r in records])),  # games won (WIN_TARGET wins)
        # battles won: the informative number against an equal opponent (self-play), where whole
        # games are rarely won
        f"{prefix}battle_win_rate": sum(r.wins for r in records) / max(1, battles),
        f"{prefix}wins": float(np.mean([r.wins for r in records])),
        f"{prefix}losses": float(np.mean([r.losses for r in records])),
        f"{prefix}rounds": float(np.mean([r.rounds for r in records])),
        f"{prefix}ret": float(np.mean([r.ret for r in records])),
        f"{prefix}steps_per_round": len(steps) / max(1, sum(r.rounds for r in records)),
        f"{prefix}invalid_rate": float(np.mean([s.invalid for s in steps])) if steps else 0.0,
        **round_stats,  # shop_actions_per_round{,_p90,_max}, forced_end_turn_rate
    }


def save_replays(records: list[EpisodeRecord], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.to_json() + "\n")
    return path


def load_replays(path: str | Path) -> list[EpisodeRecord]:
    with open(path, encoding="utf-8") as f:
        return [EpisodeRecord.from_dict(json.loads(line)) for line in f if line.strip()]

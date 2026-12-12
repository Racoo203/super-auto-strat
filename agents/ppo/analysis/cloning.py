"""Behaviour cloning from a bot: the parts that distill.py and expert.py share.
The bot is a scripted one in distill.py, and the search guided by the student itself in expert.py.

    BotGames       plays the games and returns every state with the bot's action as its label
    ValueBuffer    the value targets: states of the teacher's finished games with their returns
    cloning_loss   cross-entropy to the labels + value_coef * MSE to the returns
    fit            the epochs of minibatch steps on one batch, for any loss

A bot has no action probabilities and no V(s). So the policy target is the one action it would play
(agents/baselines/labels.py asks it inside the env workers), and the value target is what its games
really returned. Who plays is therefore drawn once per game, not per step: a return only says what
the teacher's play is worth if the teacher played the whole game. Every state is labelled, whoever
played it.
"""

import numpy as np
import torch

from ..config import PPOParams
from ..core.advantages import compute_gae
from ..core.losses import value_loss
from ..core.rollout import step_gammas


class ValueBuffer:
    """The newest `capacity` (observation, return) samples. Late in DAgger the teacher plays few games
    or none, and the value head keeps training on the samples held here."""

    def __init__(self, capacity: int, n_states: int, rng: np.random.Generator):
        if capacity < 1:
            raise ValueError(f"the value buffer must hold at least 1 sample, not {capacity}")
        self.obs = np.zeros((capacity, n_states), dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.rng = rng
        self._size = self._next = 0

    def __len__(self) -> int:
        return self._size

    def add(self, obs: np.ndarray, returns: np.ndarray) -> None:
        capacity = len(self.returns)
        obs, returns = obs[-capacity:], returns[-capacity:]
        at = (self._next + np.arange(len(returns))) % capacity
        self.obs[at], self.returns[at] = obs, returns
        self._next = (self._next + len(returns)) % capacity
        self._size = min(self._size + len(returns), capacity)

    def sample(self, n: int, device=None) -> tuple[torch.Tensor, torch.Tensor] | None:
        """n random samples (with replacement), or None while no teacher game has finished."""
        if not self._size:
            return None
        at = self.rng.integers(self._size, size=n)
        return torch.as_tensor(self.obs[at], device=device), torch.as_tensor(self.returns[at], device=device)


def game_returns(rewards: list[float], gammas: list[float]) -> np.ndarray:
    """The discounted return from each step of one finished game: GAE with lambda 1 and V = 0.
    gammas: the discount after each step (rollout.step_gammas), as PPO's value targets use it."""
    r = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
    g = torch.tensor(gammas, dtype=torch.float32).unsqueeze(1)
    done = torch.zeros_like(r)
    done[-1] = 1.0
    return compute_gae(r, torch.zeros_like(r), done, torch.zeros(1), g, 1.0)[1].squeeze(1).numpy()


class BotGames:
    """Games in a vector env whose envs are wrapped in BotLabels, continued from one collect() to the
    next. Each game is the teacher's with the chance `beta` had when the game began. The teacher's
    finished games go to `values`; those of the student never do. A game cut off at max_rounds counts
    as finished, as in compute_gae."""

    def __init__(self, envs, obs, mask, values: ValueBuffer, rng: np.random.Generator, *,
                 gamma: float, gamma_mode: str):
        self.envs, self.obs, self.mask, self.values, self.rng = envs, obs, mask, values, rng
        self.gamma, self.gamma_mode = gamma, gamma_mode
        self.labels = np.asarray(envs.get_attr("bot_action"))  # belongs to self.obs, always
        self.teacher_plays: np.ndarray | None = None  # (N,) bool, drawn at the first collect
        self._steps: list[list[tuple]] = [[] for _ in range(len(obs))]  # the teacher's unfinished games

    @torch.no_grad()
    def collect(self, student, n_steps: int, beta: float, device):
        """Play n_steps in every env. Returns (obs (n_steps*N, S), masks, labels (n_steps*N,), the share
        of those steps the teacher played)."""
        n = len(self.obs)
        if self.teacher_plays is None:
            self.teacher_plays = self.rng.random(n) < beta
        obs_buf, mask_buf, label_buf, taught = [], [], [], 0
        for _ in range(n_steps):
            obs_t = torch.as_tensor(self.obs, dtype=torch.float32, device=device)
            mask_t = torch.as_tensor(self.mask, dtype=torch.bool, device=device)
            obs_buf.append(obs_t)
            mask_buf.append(mask_t)
            label_buf.append(torch.as_tensor(self.labels, dtype=torch.long, device=device))
            action = self.labels
            if not self.teacher_plays.all():
                action = np.where(self.teacher_plays, self.labels, student.act(obs_t, mask_t)[0].cpu().numpy())
            taught += int(self.teacher_plays.sum())
            before = self.obs
            self.obs, reward, terminated, truncated, info = self.envs.step(action)
            self.mask, self.labels = info["action_mask"], info["bot_action"]
            gammas = step_gammas(info, n, self.gamma, self.gamma_mode)
            for i in np.flatnonzero(self.teacher_plays):
                self._steps[i].append((before[i], float(reward[i]), float(gammas[i])))
            for i in np.flatnonzero(np.logical_or(terminated, truncated)):
                if self._steps[i]:
                    obs, rewards, discounts = zip(*self._steps[i])
                    self.values.add(np.stack(obs), game_returns(rewards, discounts))
                    self._steps[i] = []
                self.teacher_plays[i] = self.rng.random() < beta  # who plays the next game
        return torch.cat(obs_buf), torch.cat(mask_buf), torch.cat(label_buf), taught / (n_steps * n)


def cloning_loss(student, obs: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor,
                 value_batch: tuple[torch.Tensor, torch.Tensor] | None, value_coef: float = 0.5):
    """(loss, stats): cross-entropy of the masked policy to the bot's actions + value_coef * MSE(V_student,
    return) on `value_batch`, a ValueBuffer sample (None: no value targets yet, the policy term alone)."""
    dist, _ = student.distribution(obs, mask)
    loss = ce = -dist.log_prob(labels).mean()
    agree = (dist.logits.argmax(-1) == labels).float().mean()
    stats = {"distill/ce": ce.item(), "distill/agree": agree.item()}
    if value_batch is not None:
        value_obs, returns = value_batch
        vl = value_loss(student(value_obs)[1], returns)
        loss = ce + value_coef * vl
        stats["distill/value_mse"] = vl.item()
    return loss, stats


def fit(student, opt, n: int, loss_fn, ppo: PPOParams, device=None) -> dict[str, float]:
    """ppo.n_epochs passes over n samples in minibatches of ppo.minibatch_size, one clipped optimizer step
    each. loss_fn(indices) -> (loss, stats); returns the mean of every stat over the minibatches that had it."""
    stats: dict[str, list[float]] = {}
    for _ in range(ppo.n_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, ppo.minibatch_size):
            loss, st = loss_fn(perm[start:start + ppo.minibatch_size])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), ppo.max_grad_norm)
            opt.step()
            for k, v in st.items():
                stats.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in stats.items()}

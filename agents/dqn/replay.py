"""Uniform n-step replay: a ring of (T, N) rows, one column per env, kept in RAM as numpy arrays.

Row t holds what env i saw and did at step t: obs s_t, its action mask, a_t, r_t, done_t and gamma_t (the
discount between s_t and s_{t+1}: agents/ppo/core/rollout.py step_gammas). The state after step t is row
t + 1 of the same column, so each state is stored once. The exception is the last step of a game: the
vector env resets in the same step, so there row t + 1 is the first state of the NEXT game, which says
nothing about this one. n_step_targets stops at done_t and gives such a window discount 0.

An n-step sample starting at t is

    R = r_t + gamma_t r_{t+1} + gamma_t gamma_{t+1} r_{t+2} + ...       (up to n rewards, or the game's end)
    discount = gamma_t gamma_{t+1} ... gamma_{t+n-1}, or 0 if the game ended in the window
    target = R + discount * (the value of s_{t+n})

done_t is terminated OR truncated, as in compute_gae: a game cut off at env.max_rounds counts as ended.

Memory: obs are float16 (scaled features in [0, 5], as in the logged rollouts), masks bool. With 1176
features and 132 actions a transition takes about 2.5 kB, so the default 200,000 take 0.5 GB. The arrays
are allocated up front but the OS only backs the part that has been filled.
"""

from dataclasses import dataclass

import numpy as np
import torch


def n_step_targets(rewards: np.ndarray, dones: np.ndarray, gammas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(returns (B,), discounts (B,)) of B windows of n consecutive steps, each (n, B), oldest step first.
    Nothing after the first done counts: not the rewards, and not the bootstrap (discount 0)."""
    returns = np.zeros(rewards.shape[1], dtype=np.float32)
    discounts = np.ones(rewards.shape[1], dtype=np.float32)  # product of the gammas so far; 0 once the game ended
    for r, done, gamma in zip(rewards, dones, gammas):
        returns += discounts * r
        discounts *= gamma * (1.0 - done)
    return returns, discounts


@dataclass
class Batch:
    obs: torch.Tensor         # (B, n_states) s_t
    masks: torch.Tensor       # (B, n_actions) legal actions in s_t
    actions: torch.Tensor     # (B,) a_t
    returns: torch.Tensor     # (B,) n-step reward sum
    discounts: torch.Tensor   # (B,) factor on the bootstrap value; 0 if the game ended in the window
    next_obs: torch.Tensor    # (B, n_states) s_{t+n}; another game's state where discounts is 0
    next_masks: torch.Tensor  # (B, n_actions) legal actions in s_{t+n}


class ReplayBuffer:
    """capacity: transitions over all envs, rounded down to whole rows of n_envs."""

    def __init__(self, capacity: int, n_envs: int, n_states: int, n_actions: int, n_step: int, seed: int = 0):
        self.rows, self.n_envs, self.n_step = capacity // n_envs, n_envs, n_step
        if self.rows <= n_step:
            raise ValueError(f"a replay buffer of {capacity} transitions holds {self.rows} steps of {n_envs} envs; "
                             f"{n_step}-step returns need at least {n_step + 1}")
        shape = (self.rows, n_envs)
        self.obs = np.zeros((*shape, n_states), dtype=np.float16)
        self.masks = np.zeros((*shape, n_actions), dtype=bool)
        self.actions = np.zeros(shape, dtype=np.int16)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.dones = np.zeros(shape, dtype=bool)
        self.gammas = np.zeros(shape, dtype=np.float32)
        self.pos = 0   # the row written next: once full, also the oldest one
        self.size = 0  # rows filled
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        """Transitions stored."""
        return self.size * self.n_envs

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.obs, self.masks, self.actions, self.rewards, self.dones, self.gammas))

    def add(self, obs, masks, actions, rewards, dones, gammas) -> None:
        """One step of every env, each (N, ...)."""
        t = self.pos
        self.obs[t], self.masks[t], self.actions[t] = obs, masks, actions
        self.rewards[t], self.dones[t], self.gammas[t] = rewards, dones, gammas
        self.pos = (t + 1) % self.rows
        self.size = min(self.size + 1, self.rows)

    def _row(self, age: np.ndarray) -> np.ndarray:
        """Storage rows from positions counted from the oldest row (0)."""
        return (self.pos - self.size + age) % self.rows

    def sample(self, batch_size: int, device=None) -> Batch:
        """batch_size transitions drawn uniformly, with replacement. The newest n_step rows can't start a
        window yet (row t + n is missing), so a window never runs past the newest row into the oldest."""
        starts = self.size - self.n_step
        if starts < 1:
            raise ValueError(f"{self.size} steps stored: {self.n_step}-step returns need {self.n_step + 1}")
        return self.window(self.rng.integers(starts, size=batch_size), self.rng.integers(self.n_envs, size=batch_size),
                           device)

    def window(self, age: np.ndarray, env: np.ndarray, device=None) -> Batch:
        """The n-step samples that start at (age, env), with age < size - n_step counted from the oldest row."""
        rows = self._row(age + np.arange(self.n_step)[:, None])  # (n, B)
        t, end = rows[0], self._row(age + self.n_step)
        returns, discounts = n_step_targets(self.rewards[rows, env], self.dones[rows, env], self.gammas[rows, env])

        def to_t(x, dtype=torch.float32):
            return torch.as_tensor(x).to(device=device, dtype=dtype)

        return Batch(
            obs=to_t(self.obs[t, env]), masks=to_t(self.masks[t, env], torch.bool),
            actions=to_t(self.actions[t, env], torch.long), returns=to_t(returns), discounts=to_t(discounts),
            next_obs=to_t(self.obs[end, env]), next_masks=to_t(self.masks[end, env], torch.bool),
        )

    def newest_obs(self, n_rows: int) -> torch.Tensor:
        """The observations of the last n_rows steps, (n, N, n_states) as float32."""
        n = min(n_rows, self.size)
        return torch.as_tensor(self.obs[self._row(np.arange(self.size - n, self.size))].astype(np.float32))

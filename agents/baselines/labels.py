"""BotLabels: an env wrapper that asks a scripted bot what it would do in every state.

The action goes into info["bot_action"], next to the observation and the action mask it belongs to,
and nothing about the game changes. Whoever steps the env may ignore it: agents/ppo/analysis/distill.py
uses it to clone a bot from states the student reached (DAgger). In a vector env each worker process
runs its own bot, so a slow bot (`search`) labels N envs at once.

    envs, obs, mask = make_vec_env(8, wrappers=[partial(BotLabels, bot="greedy")])
    labels = envs.get_attr("bot_action")           # the states make_vec_env's reset returned
    obs, _, _, _, info = envs.step(actions)        # info["bot_action"], (N,) ints, belongs to `obs`
"""

import gymnasium as gym

from .base import Bot
from .registry import make_bot


class BotLabels(gym.Wrapper):
    """`bot`: a name for make_bot, `options`: its constructor arguments; or a bot of this env's own. Every game starts with
    bot.reset(). The state a game ended in has no label: there is nothing left to decide. With
    SAME_STEP autoreset the vector env's info then holds the next game's first label, like its mask."""

    def __init__(self, env: gym.Env, bot: str | Bot, options: dict | None = None):
        super().__init__(env)
        self.bot = make_bot(bot, **(options or {})) if isinstance(bot, str) else bot
        self.bot_action: int | None = None  # the label of the current state (None: the game is over)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.bot.reset()
        self._label(obs, info)
        return obs, info

    def step(self, action):
        if int(action) != self.bot_action:
            self.bot.overruled()
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            self.bot_action = None
        else:
            self._label(obs, info)
        return obs, reward, terminated, truncated, info

    def _label(self, obs, info: dict) -> None:
        # the base env: bots read env.game and, for `search`, the action counter
        self.bot_action = int(self.bot.act(self.unwrapped, obs, info["action_mask"]))
        info["bot_action"] = self.bot_action

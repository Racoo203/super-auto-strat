"""SapEnv: an agent plays the shop phase; battles resolve automatically.

This file only wires the gym API together. The pieces live next to it:
  actions.py      the Discrete action table, labels, applying an action to a Game
  masking.py      which actions are legal (`info["action_mask"]`)
  observation.py  Game -> float32 vector

Illegal actions change nothing and cost `invalid_action_penalty`. Actions that only undo the
previous one (`move a->b` right after `move b->a`, or freezing the same shop slot twice in a row)
are masked too, so an agent can't waste the round toggling back and forth.

Reward: +1 for a won battle, -1 for a lost one, 0 for a draw (tunable).
A step that ran a battle sets info["round_end"] (and info["round_shop_actions"]); a round ended by
`max_shop_actions` also sets info["forced_end_turn"].
The episode ends when the game is over (out of lives or WIN_TARGET wins), and is truncated after
`max_rounds` rounds.

Opponents: `opponent_fn(game) -> Team` (default: a random team). For self-play pass a
`sap.ghosts.GhostOpponent`; every team that fights is kept in `snapshots` (`pop_snapshots()`) so
a trainer can turn it into a ghost for the other players.
"""

from typing import Callable

import gymnasium as gym
from gymnasium import spaces

from sap.battle import Outcome
from sap.errors import ActionError
from sap.game import Game
from sap.ghosts import RANDOM_SOURCE
from sap.serialize import team_to_dict
from sap.team import Team

from .actions import ACTIONS, apply_action, describe_action
from .masking import action_mask, is_legal
from .observation import OBS_HIGH, OBS_SIZE, encode_observation
from .render import render_frame


class SapEnv(gym.Env):
    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}
    describe_action = staticmethod(describe_action)

    def __init__(
        self,
        render_mode: str | None = None,
        win_reward: float = 1.0,
        loss_reward: float = -1.0,
        draw_reward: float = 0.0,
        invalid_action_penalty: float = -0.05,
        max_shop_actions: int = 30,
        max_rounds: int = 40,
        opponent_fn: Callable[[Game], Team] | None = None,
    ):
        self.render_mode = render_mode
        self.rewards = {Outcome.WIN: win_reward, Outcome.LOSS: loss_reward, Outcome.DRAW: draw_reward}
        self.invalid_action_penalty = invalid_action_penalty
        self.max_shop_actions = max_shop_actions  # the round ends automatically after this many
        self.max_rounds = max_rounds
        # e.g. sap.ghosts.GhostOpponent for self-play; default: a random team (Game.make_opponent).
        # Vector envs swap it with envs.set_attr("opponent_fn", [...]).
        self.opponent_fn = opponent_fn
        self.snapshots: list[tuple[int, Team]] = []  # fought teams, kept across episodes until popped

        self.actions = ACTIONS
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(0.0, OBS_HIGH, shape=(OBS_SIZE,), dtype="float32")
        self.game: Game | None = None
        self.shop_actions = 0
        self.last_action: int | None = None  # last applied shop action this round (undo masking)
        self.last_step: dict = {}  # what the last step did, for render(): action, reward, battle

    # --- gym API -------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.game = Game(seed=int(self.np_random.integers(2**31)))
        self.game.start("Agent")
        self.shop_actions = 0
        self.last_action = None
        self.last_step = {}
        return self._obs(), self._info()

    def step(self, action: int):
        assert self.game is not None, "call reset() first"
        action = int(action)
        info: dict = {}
        reward = 0.0
        kind = self.actions[action][0]

        if not is_legal(self.game, action, self.last_action):
            reward += self.invalid_action_penalty
            info["invalid_action"] = True
        elif kind == "end_turn":
            reward += self._end_turn(info)
        else:
            try:
                apply_action(self.game, action)
                self.last_action = action
            except ActionError:  # should not happen: the mask mirrors the rules (tested)
                reward += self.invalid_action_penalty
                info["invalid_action"] = True

        if kind != "end_turn" and not self.game.is_over:
            self.shop_actions += 1
            if self.shop_actions >= self.max_shop_actions:
                reward += self._end_turn(info)
                info["forced_end_turn"] = True

        terminated = self.game.is_over
        truncated = not terminated and self.game.round > self.max_rounds
        info.update(self._info())
        self.last_step = {
            "last_action": action, "last_reward": reward,
            "invalid": bool(info.get("invalid_action")), "battle": info.get("battle_record"),
        }
        if self.render_mode == "human":
            print(self.render())
        return self._obs(), reward, terminated, truncated, info

    def render(self, policy: str | None = None) -> str | None:
        """Text frame of the current state (see render.py). `policy` adds an overlay of the agent's
        action probabilities (agents/ppo/cli/watch.py passes one)."""
        if self.game is None:
            return None
        return render_frame(
            self.game, shop_actions=self.shop_actions, max_shop_actions=self.max_shop_actions,
            policy=policy, **self.last_step,
        )

    def action_masks(self):
        """The method sb3-contrib's MaskablePPO looks for."""
        return action_mask(self.game, self.last_action)

    # --- helpers ---------------------------------------------------------------
    def _end_turn(self, info: dict) -> float:
        # the round ends here, whether the agent ended it or max_shop_actions did: trainers that
        # discount per round (agents/ppo gamma_mode="round") apply gamma on exactly these steps
        info["round_end"] = True
        info["round_shop_actions"] = self.shop_actions  # shop actions taken before the battle
        opponent = self.opponent_fn(self.game) if self.opponent_fn else self.game.make_opponent()
        source = getattr(self.opponent_fn, "last_source", RANDOM_SOURCE)
        opponent_str = str(opponent)
        opponent_team = team_to_dict(opponent)
        round_ = self.game.round
        team = self.game.finish_shop()
        self.snapshots.append((round_, team.copy()))  # this team becomes a ghost for others
        team_dict = team_to_dict(team)  # before the battle: what actually lined up
        result = self.game.play_battle(opponent)
        self.game.record_result(result)
        self.shop_actions = 0
        self.last_action = None  # new round: nothing to undo
        info["battle"] = result.outcome.value
        info["battle_log"] = result.log
        info["opponent_source"] = source
        info["battle_round"] = round_  # info["round"] is overwritten with the next round's
        info["battle_record"] = {
            "outcome": result.outcome.value, "opponent": opponent_str, "log": result.log,
            "opponent_source": source, "round": round_,
            # structured copies (sap/serialize.py) for analysis and datasets
            "team": team_dict, "opponent_team": opponent_team,
        }
        return self.rewards[result.outcome]

    def pop_snapshots(self) -> list[tuple[int, Team]]:
        """(round, team) of every team that fought since the last call: ghosts for other players.
        Vector envs: `envs.call("pop_snapshots")`."""
        out, self.snapshots = self.snapshots, []
        return out

    def _info(self) -> dict:
        g = self.game
        return {
            "action_mask": self.action_masks(),
            "round": g.round, "lives": g.lives, "wins": g.wins, "losses": g.losses,
            "draws": g.draws, "credits": g.store.credits, "won": g.won,
        }

    def _obs(self):
        return encode_observation(self.game, self.shop_actions, self.max_shop_actions, self.max_rounds)

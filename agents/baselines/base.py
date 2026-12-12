"""Shared pieces of the scripted bots.

A bot reads the game through `env.game` (store, team, credits, round), lists the actions it would
like in order of preference, and plays the first one the action mask allows. If none is legal it
ends the turn (always legal), so a bot never takes an illegal action. Bots draw no random numbers:
a game is fully determined by the env seed.
"""

from collections.abc import Iterable

import numpy as np

from sap.env import ACTIONS, SapEnv
from sap.pets import Pet

BOT_SOURCE = -3  # GhostPool source id of teams built by a scripted bot (cf. sap.ghosts.RANDOM_SOURCE)

INDEX = {a: i for i, a in enumerate(ACTIONS)}
END_TURN = INDEX[("end_turn", None, None)]
REROLL = INDEX[("reroll", None, None)]


def buy_pet(slot: int, target: int | None = None) -> int:
    """Buy shop pet `slot` into a free team slot (target None) or stack it onto team[target]."""
    return INDEX[("buy_pet", slot, target)]


def buy_item(slot: int, target: int = 0) -> int:
    return INDEX[("buy_item", slot, target)]


def sell(idx: int) -> int:
    return INDEX[("sell", idx, None)]


def combine(src: int, dst: int) -> int:
    return INDEX[("combine", src, dst)]


def strength(pet: Pet) -> int:
    return pet.attack + pet.health


class Bot:
    """Base class of the scripted bots (implements agents.ppo.evaluation.evaluate.Policy)."""

    name = "bot"

    def reset(self) -> None:
        """Called before each game; bots that keep per-turn state override it."""

    def overruled(self) -> None:
        """The action `act` just returned was not played: someone else chose another one (see
        labels.py). Bots that count their own actions override it to take the last one back."""

    def act(self, env: SapEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        return self.first_legal(mask, self.preferences(env))

    def preferences(self, env: SapEnv) -> Iterable[int]:
        """Actions in order of preference (illegal ones are skipped)."""
        raise NotImplementedError

    @staticmethod
    def first_legal(mask: np.ndarray, candidates: Iterable[int]) -> int:
        for a in candidates:
            if mask[a]:
                return int(a)
        return END_TURN

    # --- views of the shop and team ---------------------------------------------------
    @staticmethod
    def shop_pets(env: SapEnv) -> list[tuple[int, Pet]]:
        """(slot, pet) for every pet on offer, strongest first (ties: higher tier, lower slot)."""
        pets = [(s, p) for s, p in enumerate(env.game.store.pet_slots) if p is not None]
        return sorted(pets, key=lambda sp: (-strength(sp[1]), -sp[1].tier, sp[0]))

    @staticmethod
    def stacks(env: SapEnv, targets: Iterable[int] | None = None) -> list[int]:
        """buy_pet actions that stack a shop pet onto a same-name team pet (one of `targets`)."""
        team = env.game.team
        targets = range(len(team)) if targets is None else list(targets)
        return [buy_pet(s, t) for s, p in Bot.shop_pets(env) for t in targets if team[t].name == p.name]

    @staticmethod
    def combines(env: SapEnv, targets: Iterable[int] | None = None) -> list[int]:
        """combine actions that merge two same-name team pets (into one of `targets`)."""
        team = env.game.team
        targets = range(len(team)) if targets is None else list(targets)
        return [combine(a, b) for b in targets for a in range(len(team))
                if a != b and team[a].name == team[b].name]

    @staticmethod
    def foods(env: SapEnv, target: int = 0) -> list[int]:
        """buy_item actions for every food on offer: targeted foods go to team[target]."""
        return [buy_item(s, target if slot.item.targeted else 0)
                for s, slot in enumerate(env.game.store.item_slots) if slot is not None]

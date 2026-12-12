"""The scripted bots. Each one lists the moves it wants, best first; Bot.act plays the first legal
one, and ends the turn when nothing it wants is legal."""

from collections.abc import Iterable

from sap import config
from sap.env import SapEnv

from .base import END_TURN, REROLL, Bot, buy_pet, sell, strength


class GreedyBot(Bot):
    """Spends every coin on immediate strength:
    1. merge duplicates already on the team, 2. buy a pet that stacks onto a duplicate,
    3. buy the strongest pet into a free slot, 4. if the team is full and the best shop pet is
    stronger than the weakest team pet, sell the weakest (only when the buy is then affordable),
    5. buy food for the front pet, 6. end the turn."""

    name = "greedy"

    def preferences(self, env: SapEnv) -> Iterable[int]:
        store, team = env.game.store, env.game.team
        yield from self.combines(env)
        yield from self.stacks(env)
        shop = self.shop_pets(env)
        yield from (buy_pet(s) for s, _ in shop)
        if team.is_full and shop and len(team):
            weakest = min(range(len(team)), key=lambda i: (strength(team[i]), team[i].level, i))
            if (strength(shop[0][1]) > strength(team[weakest])
                    and store.credits + store.sell_value(team[weakest]) >= config.PET_COST):
                yield sell(weakest)
        yield from self.foods(env, target=0)
        yield END_TURN


class StackerBot(Bot):
    """Levels one or two "core" pets (highest level, then xp, then strength): stacks shop copies
    and team duplicates onto them first, then onto any pet, fills empty slots with the strongest
    pets, and once the team is full rerolls (at most `max_rerolls` per turn, only while a found copy
    would still be affordable) looking for more copies. Leftover gold buys food for the best core
    pet. It never sells."""

    name = "stacker"

    def __init__(self, n_core: int = 2, max_rerolls: int = 4):
        self.n_core = n_core
        self.max_rerolls = max_rerolls
        self.reset()

    def reset(self) -> None:
        self._round = None
        self._rerolls = 0
        self._rerolled = False  # the last action was a reroll

    def core(self, env: SapEnv) -> list[int]:
        team = env.game.team
        order = sorted(range(len(team)), key=lambda i: (-team[i].level, -team[i].xp, -strength(team[i]), i))
        return order[: self.n_core]

    def act(self, env, obs, mask):
        if env.game.round != self._round:
            self._round, self._rerolls = env.game.round, 0
        action = super().act(env, obs, mask)
        self._rerolled = action == REROLL
        self._rerolls += self._rerolled
        return action

    def overruled(self) -> None:
        self._rerolls -= self._rerolled
        self._rerolled = False

    def preferences(self, env: SapEnv) -> Iterable[int]:
        store, team = env.game.store, env.game.team
        core = self.core(env)
        yield from self.stacks(env, core)
        yield from self.combines(env, core)
        yield from self.stacks(env)
        yield from (buy_pet(s) for s, _ in self.shop_pets(env))
        if (team.is_full and self._rerolls < self.max_rerolls
                and store.credits >= config.REROLL_COST + config.PET_COST):
            yield REROLL
        yield from self.foods(env, target=core[0] if core else 0)
        yield END_TURN


class BuyOneBot(Bot):
    """A weak floor: buys one pet per turn (the leftmost affordable one, into a free slot, else
    stacked onto a duplicate), never buys food, and ends the turn."""

    name = "buy_one"

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._bought_round = None
        self._bought = False  # the last action was the buy

    def act(self, env, obs, mask):
        self._bought = False
        if env.game.round == self._bought_round:
            return END_TURN
        action = super().act(env, obs, mask)
        if action != END_TURN:
            self._bought_round, self._bought = env.game.round, True
        return action

    def overruled(self) -> None:
        if self._bought:
            self.reset()

    def preferences(self, env: SapEnv) -> Iterable[int]:
        slots = [s for s, p in enumerate(env.game.store.pet_slots) if p is not None]
        yield from (buy_pet(s) for s in slots)
        yield from self.stacks(env)
        yield END_TURN

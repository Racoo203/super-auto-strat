"""The scripted bots. Each one lists the moves it wants, best first; Bot.act plays the first legal
one, and ends the turn when nothing it wants is legal."""

from collections.abc import Iterable

from sap import config
from sap.env import SapEnv

from .base import END_TURN, Bot, buy_pet, sell, strength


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


BOTS: dict[str, type[Bot]] = {"greedy": GreedyBot}


def make_bot(name: str) -> Bot:
    """A new bot by name (see BOTS)."""
    try:
        return BOTS[name]()
    except KeyError:
        raise ValueError(f"unknown bot {name!r}; choose from {sorted(BOTS)}") from None

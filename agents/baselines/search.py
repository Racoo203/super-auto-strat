"""One-turn search: plan a whole shop turn on copies of the game, score end teams in battles.

This file's building blocks:
  clone_game   an independent copy of a Game with its own rng, so planning never peeks at the
               random draws (rerolls, level-up pets, random abilities) the real game will make
  state_key    the contents of team and shop as a hashable value (pets compare by identity)
  BattleScorer mean battle outcome of a team against a fixed panel of ghosts near its round
"""

import copy
import random
from functools import lru_cache
from pathlib import Path

from sap.battle import Outcome, fight
from sap.game import Game
from sap.ghosts import GhostPool
from sap.pets import Pet
from sap.store import ShopItem
from sap.team import Team

DEFAULT_GHOSTS = Path(__file__).resolve().parents[2] / "benchmarks" / "bench-v1.jsonl"
OUTCOME_SCORE = {Outcome.WIN: 1.0, Outcome.DRAW: 0.0, Outcome.LOSS: -1.0}


# --- copies and keys -----------------------------------------------------------------------------
def clone_game(game: Game, rng: random.Random) -> Game:
    """A copy of `game` that shares no mutable state with it and draws from `rng` instead of the
    game's own generator. Several times faster than copy.deepcopy."""
    twin: dict[int, object] = {}  # id(original) -> its copy; frozen slots and links go by identity

    def pet(p: Pet | None) -> Pet | None:
        if p is not None:
            twin[id(p)] = p = p.copy()
        return p

    def item(i: ShopItem | None) -> ShopItem | None:
        if i is not None:
            twin[id(i)] = i = ShopItem(i.item, i.price)
        return i

    new, store = copy.copy(game), copy.copy(game.store)
    new.rng = store.rng = rng
    new.store = store
    new.team = Team(game.team.name, [pet(p) for p in game.team], game.team.max_size)
    store.pet_slots = [pet(p) for p in store.pet_slots]
    store.item_slots = [item(i) for i in store.item_slots]
    store.frozen = {twin[id(x)] for x in store.frozen if id(x) in twin}
    store.links = {twin[id(p)]: twin[id(q)] for p, q in store.links.items() if id(p) in twin and id(q) in twin}
    store.log = []
    return new


def _pet_key(p: Pet | None) -> tuple | None:
    if p is None:
        return None
    return (p.name, p.base_attack, p.base_health, p.damage, p.xp, p.temp_attack, p.temp_health,
            p.sell_bonus, p.perk.name if p.perk else None, tuple(sorted(p.state.items())))


def team_key(team: Team) -> tuple:
    return tuple(_pet_key(p) for p in team)


def state_key(game: Game) -> tuple:
    """Everything the rest of the turn depends on, except the rng."""
    s = game.store
    return (
        game.round, team_key(game.team), s.credits, s.pet_bonus,
        tuple((_pet_key(p), s.is_frozen(p), s.is_linked(p)) for p in s.pet_slots),
        tuple((i.item.name, i.price, s.is_frozen(i)) if i else None for i in s.item_slots),
    )


# --- scoring -------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _load_pool(path: Path) -> GhostPool:
    return GhostPool.load(path)  # refuses a pool from another engine version


def load_ghosts(ghosts: str | Path | GhostPool) -> GhostPool:
    """The pool itself, or the one saved at a path (read once per process)."""
    return ghosts if isinstance(ghosts, GhostPool) else _load_pool(Path(ghosts).resolve())


def ghost_panel(pool: GhostPool, round_: int, k: int, seed: int = 0) -> list[Team]:
    """Up to `k` different ghost teams from rounds `round_` - 1 .. + 1, drawn with a fixed seed. If
    there are none, from the nearest earlier round that has some, else the nearest later one."""
    by_round: dict[int, list[Team]] = {}
    for _, g in pool.ghosts():
        by_round.setdefault(g.round, []).append(g.team)
    if not by_round:
        raise ValueError("the search bot needs ghosts to score teams against, but its pool is empty")
    near = [r for r in (round_ - 1, round_, round_ + 1) if r in by_round]
    if not near:
        near = [min(by_round, key=lambda r: (r > round_, abs(r - round_)))]
    teams = [t for r in near for t in by_round[r]]
    return random.Random(f"panel {seed} {round_}").sample(teams, min(k, len(teams)))


class BattleScorer:
    """Scores the team a game would fight with now: mean of +1 win, 0 draw, -1 loss over a panel of
    ghosts. Ghost i always uses the same battle seed, so teams are compared on equal luck and the
    score is reproducible. Battles are remembered per team."""

    def __init__(self, panel: list[Team], seed: int = 0):
        self.panel = panel
        self.seed = seed
        self._outcomes: dict[tuple, list[float]] = {}

    def score(self, game: Game, n: int | None = None) -> float:
        """Mean outcome against the first `n` ghosts of the panel (None = all)."""
        n = len(self.panel) if n is None else min(n, len(self.panel))
        if not len(game.team):
            return -1.0  # an empty team loses automatically
        end = clone_game(game, random.Random(self.seed))
        team = end.finish_shop()  # end-of-turn abilities
        outcomes = self._outcomes.setdefault(team_key(team), [])
        for i in range(len(outcomes), n):
            result = fight(team, self.panel[i], rng=random.Random(self.seed + i))
            outcomes.append(OUTCOME_SCORE[result.outcome])
        return sum(outcomes[:n]) / n

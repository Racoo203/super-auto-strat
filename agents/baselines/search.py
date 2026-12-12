"""The one-turn search bot: plans a whole shop turn on copies of the game, scores the end teams in
simulated battles against ghosts, and plays the best plan.

SearchBot.plan, in order:
  1. beam search over buy / sell / combine / food actions, ranked by a cheap estimate of strength
  2. the most promising end teams fight a few ghosts each, the best of those the whole panel
  3. the finalists try other lineups (`move` actions), judged by the same battles
  4. rerolling is tried as a last step: reroll a copy with made-up luck, let the greedy bot finish
     the turn, average a few such samples; the turn is planned again on the real new shop

Pieces:
  clone_game   an independent copy of a Game with its own rng, so planning never peeks at the
               random draws (rerolls, level-up pets, random abilities) the real game will make
  state_key    the contents of team and shop as a hashable value (pets compare by identity)
  BattleScorer mean battle outcome of a team against a fixed panel of ghosts near its round

A subclass can guide the search with what it knows about actions and end states: SearchBot.action_prior
and SearchBot.leaf_bonus, both unused here (agents/ppo/analysis/guided_search.py uses them).
"""

import copy
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from sap import config

from sap.battle import Outcome, fight
from sap.env.actions import ACTIONS, apply_action
from sap.env.masking import is_legal
from sap.game import Game
from sap.ghosts import GhostPool
from sap.pets import Pet
from sap.store import ShopItem
from sap.team import Team

from .base import END_TURN, REROLL, Bot, strength
from .bots import GreedyBot

DEFAULT_GHOSTS = Path(__file__).resolve().parents[2] / "benchmarks" / "bench-v1.jsonl"
# What the beam expands. Left out: end_turn (every node is a possible end), reroll (random, handled
# as a last step), freezing (no effect this turn) and move (lineups are searched at the end: their
# permutations would fill the beam without changing the team).
BEAM_ACTIONS = [i for i, (kind, *_) in enumerate(ACTIONS) if kind in ("buy_pet", "buy_item", "sell", "combine")]
MOVES = [i for i, (kind, *_) in enumerate(ACTIONS) if kind == "move"]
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

    def forget(self) -> None:
        self._outcomes.clear()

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


# --- the cheap estimate that ranks beam nodes ------------------------------------------------------
def team_value(team: Team) -> float:
    """Rough long-term worth of a team: stats, plus a bit for tier, experience, levels and perks."""
    return sum(strength(p) + p.tier + 1.5 * p.xp + 3.0 * (p.level - 1) + (2.0 if p.perk else 0.0) for p in team)


def potential(game: Game) -> float:
    """What the unspent gold could still add: the strongest shop pets into the free slots, then one
    point per coin left. Without it, selling a pet to buy a better one would look like a loss."""
    store, gold, value = game.store, game.store.credits, 0.0
    free = game.team.max_size - len(game.team)
    for s in sorted((strength(p) + p.tier for p in store.pet_slots if p), reverse=True)[:free]:
        if gold < config.PET_COST:
            break
        gold -= config.PET_COST
        value += s
    return value + gold


# --- the bot -------------------------------------------------------------------------------------
@dataclass
class Node:
    """A state reached on a copy: `keys[i]` is the state before `actions[i]`, keys[-1] the end.
    `prior` is the sum of SearchBot.action_prior over the actions, `bonus` SearchBot.leaf_bonus of the
    state once it was asked for."""

    game: Game
    actions: tuple[int, ...]
    keys: tuple[tuple, ...]
    last_action: int | None = None  # for the rule against undoing the previous action
    prior: float = 0.0
    bonus: float | None = None

    def child(self, action: int, rng: random.Random) -> "Node":
        game = clone_game(self.game, rng)
        apply_action(game, action)
        return Node(game, (*self.actions, action), (*self.keys, state_key(game)), action)


@dataclass
class Plan:
    """Actions to play, the state expected before each one, and the expected battle score (plus the
    leaf bonus, if the search is guided).
    `keys` is one longer than `actions` (the state the turn should end in), except for a plan that
    ends in a reroll: nobody knows the state after it."""

    actions: tuple[int, ...]
    keys: tuple[tuple, ...]
    score: float = float("nan")


class SearchBot(Bot):
    """Plans the whole turn, then plays the plan (see the top of this file). Plans again at the
    start of a round, after a reroll, and when the game is not in the state the plan expected (a
    random ability or level-up pet came out differently).

    beam       nodes kept per depth
    depth      most buy / sell / combine / food actions in one plan
    k_ghosts   ghosts each finalist fights
    ghosts     a GhostPool or the path of a saved one; ghosts from the current round +-1 are used
    budget_ms  thinking time per turn, over all its plans; 0 = no limit. With a limit the search
               returns the best plan found in time, so games depend on the machine's speed
    seed       seed of the ghost panel, the battles and the luck on copies
    """

    name = "search"
    screen_ghosts = 8     # ghosts every candidate fights before the best go on to all k_ghosts
    candidates = 3        # candidates screened, as a multiple of `beam`
    finalists = 6         # candidates that fight all k_ghosts
    lineups = 2           # finalists whose lineup is improved
    lineup_moves = 3      # most moves added to a plan
    reroll_states = 3     # states to try a reroll from ...
    reroll_samples = 4    # ... and made-up shops for each

    def __init__(self, beam: int = 16, depth: int = 12, k_ghosts: int = 32,
                 ghosts: str | Path | GhostPool = DEFAULT_GHOSTS, budget_ms: float = 0, seed: int = 0):
        if beam < 1 or depth < 1 or k_ghosts < 1 or budget_ms < 0:
            raise ValueError("beam, depth and k_ghosts must be at least 1 and budget_ms at least 0")
        self.beam, self.depth, self.k_ghosts = beam, depth, k_ghosts
        self.ghosts, self.budget_ms, self.seed = ghosts, budget_ms, seed
        self._scorers: dict[int, BattleScorer] = {}  # per round; panels are the same in every game
        self._clear()

    def _clear(self) -> None:
        self._plan: Plan | None = None
        self._step = 0
        self._round: int | None = None
        self._spent = 0.0  # seconds spent planning this round

    def reset(self) -> None:
        self._clear()
        load_ghosts(self.ghosts)  # before the game starts, not on the first turn's budget
        for scorer in self._scorers.values():
            scorer.forget()

    def act(self, env, obs, mask) -> int:
        game = env.game
        if game.round != self._round:
            self._clear()
            self._round = game.round
        if not self._on_plan(game):
            start = time.perf_counter()
            deadline = start + self.budget_ms / 1000 - self._spent if self.budget_ms else None
            left = env.max_shop_actions - env.shop_actions
            self._plan = self.plan(game, env.last_action, left, salt=env.shop_actions, deadline=deadline)
            self._step = 0
            self._spent += time.perf_counter() - start
        if self._step >= len(self._plan.actions):
            return END_TURN
        action = self._plan.actions[self._step]
        self._step += 1
        return self.first_legal(mask, [action])

    def _on_plan(self, game: Game) -> bool:
        plan = self._plan
        return plan is not None and self._step < len(plan.keys) and plan.keys[self._step] == state_key(game)

    def scorer(self, round_: int) -> BattleScorer:
        if round_ not in self._scorers:
            panel = ghost_panel(load_ghosts(self.ghosts), round_, self.k_ghosts, self.seed)
            self._scorers[round_] = BattleScorer(panel, self.seed)
        return self._scorers[round_]

    # --- hooks for a guided search -----------------------------------------------------------------
    def action_prior(self, nodes: list[Node]) -> list[Sequence[float]] | None:
        """For each beam node, points per action index: added, summed along the plan, to the cheap
        estimate that decides which nodes the beam keeps. Only legal beam actions are read. None: no prior."""
        return None

    def leaf_bonus(self, nodes: list[Node]) -> list[float] | None:
        """For each end state (the shop is done, the battle not fought yet), points added to its battle
        score (-1 .. 1) wherever end states are compared. Must not depend on what else is in `nodes`.
        None: the battles alone decide."""
        return None

    def _add_bonus(self, nodes: list[Node]) -> None:
        new = [n for n in nodes if n.bonus is None]
        for node, bonus in zip(new, (self.leaf_bonus(new) if new else None) or [0.0] * len(new), strict=True):
            node.bonus = bonus

    # --- planning --------------------------------------------------------------------------------
    def plan(self, game: Game, last_action: int | None = None, max_actions: int = 30, salt: int = 0,
             deadline: float | None = None) -> Plan:
        """The best plan for the rest of this turn, at most `max_actions` long. `game` is not
        changed and its rng is not read. `salt` varies the made-up luck between plans of one round;
        `deadline` is a time.perf_counter() value."""

        def late() -> bool:
            return deadline is not None and time.perf_counter() >= deadline

        luck = random.Random(f"luck {self.seed} {game.round} {salt}").getrandbits(48)
        scorer = self.scorer(game.round)
        root = Node(clone_game(game, random.Random(luck)), (), (state_key(game),), last_action)
        greedy = self._greedy(root, luck, max_actions)
        nodes = self._beam_search(root, luck, max_actions, late)

        # end states with the same team are the same candidate: keep the shortest way there
        unique: dict[tuple, Node] = {}
        for node in sorted([greedy, *nodes], key=lambda n: len(n.actions)):
            unique.setdefault(team_key(node.game.team), node)
        ranked = sorted(unique.values(), key=lambda n: -team_value(n.game.team))[: self.candidates * self.beam]

        def best_first(nodes: list[Node], n_ghosts: int | None) -> list[tuple[tuple, Node]]:
            scored = []
            if not late():
                self._add_bonus(nodes)
            for node in nodes:
                if late():
                    break
                score = scorer.score(node.game, n_ghosts) + (node.bonus or 0.0)
                rank = (score, team_value(node.game.team), -len(node.actions))
                scored.append((rank, node))
            return sorted(scored, key=lambda x: x[0], reverse=True)

        screened = best_first(ranked, self.screen_ghosts)
        if not screened:
            return Plan(greedy.actions, greedy.keys)  # no time for a single battle
        finals = best_first([n for _, n in screened[: self.finalists]], None) or screened
        improved = [self._improve_lineup(x, luck, max_actions, best_first) for x in finals[: self.lineups]]
        rank, best = max([*improved, *finals[self.lineups:]], key=lambda x: x[0])

        reroll = self._best_reroll([root, *nodes], luck, max_actions, scorer, late)
        if reroll and reroll[0] > rank[:2]:
            (score, _), node = reroll
            return Plan((*node.actions, REROLL), node.keys, score)
        return Plan(best.actions, best.keys, rank[0])

    def _beam_search(self, root: Node, luck: int, max_actions: int, late) -> list[Node]:
        """Every node the beam kept, the root included."""
        kept, level, seen = [root], [root], {root.keys[-1]}
        for d in range(1, min(self.depth, max_actions) + 1):
            children = []
            prior = None if late() else self.action_prior(level)
            for i, node in enumerate(level):
                if late():
                    break
                for action in BEAM_ACTIONS:
                    if is_legal(node.game, action, node.last_action):
                        child = node.child(action, random.Random(luck + d))
                        if child.keys[-1] not in seen:
                            seen.add(child.keys[-1])
                            if prior is not None:
                                child.prior = node.prior + float(prior[i][action])
                            children.append(child)
            level = sorted(children, key=lambda n: -(team_value(n.game.team) + potential(n.game) + n.prior))[: self.beam]
            if not level:
                break
            kept += level
        return kept

    @staticmethod
    def _greedy(node: Node, luck: int, max_actions: int) -> Node:
        """`node` continued by the greedy bot to the end of the turn."""
        bot = GreedyBot()
        while len(node.actions) < max_actions:
            wanted = bot.preferences(SimpleNamespace(game=node.game))
            action = next(a for a in wanted if is_legal(node.game, a, node.last_action))
            if action == END_TURN:
                break
            node = node.child(action, random.Random(luck + len(node.actions) + 1))
        return node

    def _improve_lineup(self, ranked: tuple[tuple, Node], luck: int, max_actions: int, best_first):
        """Hill climbing over `move` actions: screen every move, give the best few the whole panel,
        keep the best while it wins more battles."""
        for _ in range(self.lineup_moves):
            rank, node = ranked
            if rank[0] - (node.bonus or 0.0) >= 1.0 or len(node.actions) >= max_actions:
                break  # already beats the whole panel, or no actions left
            rng = random.Random(luck)  # moving a pet draws nothing
            moved = [node.child(a, rng) for a in MOVES if is_legal(node.game, a, node.last_action)]
            screened = best_first(list({n.keys[-1]: n for n in moved}.values()), self.screen_ghosts)
            full = best_first([n for _, n in screened[:3]], None)
            if not full or full[0][0][0] <= rank[0]:
                break
            ranked = full[0]
        return ranked

    def _best_reroll(self, nodes: list[Node], luck: int, max_actions: int, scorer: BattleScorer, late):
        """((mean score, mean team value), node) of the best state to reroll from, or None. Only
        states that can still buy a pet after paying for the reroll are tried."""
        able = [n for n in nodes if len(n.actions) < max_actions
                and n.game.store.credits >= config.REROLL_COST + config.PET_COST]
        able.sort(key=lambda n: -(team_value(n.game.team) + 2.0 * n.game.store.credits))
        best = None
        for node in able[: self.reroll_states]:
            ends, scores, values = [], [], []
            for i in range(self.reroll_samples):
                if late():
                    return best
                rolled = node.child(REROLL, random.Random(luck + 1000 + i))
                end = self._greedy(rolled, luck + 1000 * (i + 1), max_actions)
                ends.append(end)
                scores.append(scorer.score(end.game))
                values.append(team_value(end.game.team))
            self._add_bonus(ends)
            rank = (sum(s + e.bonus for s, e in zip(scores, ends)) / len(ends), sum(values) / len(values))
            if best is None or rank > best[0]:
                best = (rank, node)
        return best

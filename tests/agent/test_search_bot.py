"""The one-turn search bot (agents/baselines/search.py): copies, scoring, planning, CLI."""

import random

import pytest

pytest.importorskip("torch")  # agents.baselines.play uses agents.ppo.evaluation.evaluate

from agents.baselines.search import BattleScorer, clone_game, ghost_panel, state_key  # noqa: E402
from sap.env.actions import ACTIONS, apply_action  # noqa: E402
from sap.env.masking import is_legal  # noqa: E402
from sap.game import Game  # noqa: E402
from sap.ghosts import Ghost, GhostPool  # noqa: E402
from sap.pets import Pet, make_pet  # noqa: E402
from sap.team import Team  # noqa: E402


def pool_of(*teams: tuple[int, Team]) -> GhostPool:
    pool = GhostPool()
    pool.add([Ghost(team, rnd) for rnd, team in teams], random.Random(0), frozen=True)
    return pool


def game_with(team: list[Pet], shop: list[Pet], credits: int = 10, seed: int = 0) -> Game:
    """A round-1 game with a hand-built team and shop, and no food on offer."""
    game = Game(seed=seed)
    game.start("Agent")
    game.team.pets = list(team)
    game.store.pet_slots, game.store.item_slots, game.store.credits = list(shop), [], credits
    return game


# --- copies ------------------------------------------------------------------------------------
def test_playing_on_a_clone_leaves_the_game_and_its_rng_alone():
    for seed in range(5):
        game, pick = Game(seed=seed), random.Random(seed)
        game.start("Agent")
        for _ in range(3):  # a few rounds in, so the team and shop hold something
            game.buy_pet(0)
            game.end_turn()
        before, rng_before = state_key(game), game.rng.getstate()
        clone = clone_game(game, random.Random(1))
        assert state_key(clone) == before
        for _ in range(15):
            legal = [a for a, (kind, *_) in enumerate(ACTIONS) if kind != "end_turn" and is_legal(clone, a)]
            apply_action(clone, pick.choice(legal))
        clone.finish_shop()
        assert state_key(game) == before and game.rng.getstate() == rng_before


def test_clone_keeps_frozen_slots_and_linked_pets():
    game = game_with([], [make_pet("Ant")])
    first, second = game.store.add_level_up_pair()
    game.freeze_pet(2)
    clone = clone_game(game, random.Random(0))
    a, b, ant = clone.store.pet_slots
    assert clone.store.links == {a: b, b: a} and clone.store.frozen == {ant}
    assert first not in clone.store.links
    clone.buy_pet(0)
    assert clone.store.pet_slots[1] is None  # the copied link still removes the partner
    assert game.store.pet_slots[:2] == [first, second]


# --- scoring -----------------------------------------------------------------------------------
def test_panel_uses_neighbouring_rounds_then_the_nearest_earlier_one():
    pool = pool_of(*[(r, Team(f"r{r}", [make_pet("Ant", level=1) for _ in range(min(r, 5))])) for r in (1, 2, 3, 5)])

    def rounds(round_):
        return sorted(t.name for t in ghost_panel(pool, round_, 32))

    assert rounds(2) == ["Ghost p0 r1", "Ghost p0 r2", "Ghost p0 r3"]
    assert rounds(9) == ["Ghost p0 r5"]
    assert len(ghost_panel(pool, 2, 2)) == 2
    with pytest.raises(ValueError, match="empty"):
        ghost_panel(GhostPool(), 1, 4)


def test_score_is_the_mean_outcome_and_an_empty_team_loses():
    weak, strong = Team("w", [Pet("Fish", 1, 1)]), Team("s", [Pet("Fish", 50, 50)])
    game = game_with([Pet("Fish", 10, 10)], [])
    assert BattleScorer([weak]).score(game) == 1.0
    assert BattleScorer([strong]).score(game) == -1.0
    assert BattleScorer([weak, strong]).score(game) == 0.0
    assert BattleScorer([weak, strong]).score(game, 1) == 1.0  # only the first ghost
    assert BattleScorer([weak]).score(game_with([], [])) == -1.0

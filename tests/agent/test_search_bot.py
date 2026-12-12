"""The one-turn search bot (agents/baselines/search.py): copies, scoring, planning, CLI."""

import random
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")  # agents.baselines.play uses agents.ppo.evaluation.evaluate

from agents.baselines import make_bot  # noqa: E402
from agents.baselines.base import REROLL, buy_pet  # noqa: E402
from agents.baselines.bots import GreedyBot  # noqa: E402
from agents.baselines.play import main  # noqa: E402
from agents.baselines.search import BattleScorer, SearchBot, clone_game, ghost_panel, state_key  # noqa: E402
from agents.ppo.evaluation.evaluate import Policy, play_episode  # noqa: E402
from sap.env import SapEnv  # noqa: E402
from sap.env.actions import ACTIONS, apply_action  # noqa: E402
from sap.env.masking import is_legal  # noqa: E402
from sap.game import Game  # noqa: E402
from sap.ghosts import Ghost, GhostPool  # noqa: E402
from sap.pets import Pet, make_pet  # noqa: E402
from sap.team import Team  # noqa: E402


SMALL = dict(beam=3, depth=5, k_ghosts=4)  # fast settings; the ghosts are the default benchmark's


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


# --- planning ----------------------------------------------------------------------------------
def test_search_takes_only_legal_actions_over_ten_games():
    bot = make_bot("search", **SMALL)
    assert isinstance(bot, Policy)
    env = SapEnv()
    for seed in range(10):
        bot.reset()
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            mask = info["action_mask"]
            action = bot.act(env, obs, mask)
            assert mask[action], f"illegal action {action} (seed {seed})"
            obs, _, terminated, truncated, info = env.step(action)
            assert not info.get("invalid_action")
            done = terminated or truncated


def test_search_is_deterministic_and_keeps_nothing_between_games():
    def actions(bot, seed):
        return [s.action for s in play_episode(bot, SapEnv(), seed=seed, record_frames=False).steps]

    bot = make_bot("search", **SMALL)
    first = actions(bot, 3)
    actions(bot, 4)
    assert actions(bot, 3) == first == actions(make_bot("search", **SMALL), 3)


def test_search_buys_the_pet_that_beats_the_ghosts():
    """Gold for one pet. The 1/12 has the most stats but loses to the 3/6 ghost; the 6/4 wins."""
    ghosts = pool_of(*[(1, Team("g", [Pet("Fish", 3, 6)])) for _ in range(8)])
    game = game_with([], [Pet("Pig", 1, 12), Pet("Beaver", 6, 4)], credits=3)
    plan = SearchBot(ghosts=ghosts, k_ghosts=8).plan(game)
    assert plan.actions == (buy_pet(1),) and plan.score == 1.0

    env = SapEnv()
    env.reset(seed=0)
    env.game = game
    assert GreedyBot().act(env, None, env.action_masks()) == buy_pet(0)  # stats alone pick the loser


def test_search_changes_the_lineup_when_only_that_wins():
    """No gold: only moving a pet can change the result."""
    team = [Pet("Beaver", 1, 1), Pet("Fish", 5, 6)]
    ghosts = pool_of((1, Team("g", [Pet("Pig", 5, 5), Pet("Fish", 1, 1)])))
    for pets in (team, team[::-1]):
        game = game_with([p.copy() for p in pets], [], credits=0)
        bot = SearchBot(ghosts=ghosts, k_ghosts=1)
        plan = bot.plan(game)
        scores = [bot.scorer(1).score(game_with([p.copy() for p in q], [])) for q in (team, team[::-1])]
        assert plan.score == max(scores)
    assert scores[0] != scores[1]


def test_plan_does_not_depend_on_the_real_rng():
    """The bot must not foresee rerolls: a game with the same contents and other luck gets the same plan."""
    env = SapEnv()
    env.reset(seed=5)
    bot = SearchBot(**SMALL)
    plan = bot.plan(env.game)
    env.game.rng.seed(999)
    state = env.game.rng.getstate()
    assert SearchBot(**SMALL).plan(env.game) == plan
    assert env.game.rng.getstate() == state


def test_search_rerolls_a_bad_shop_and_then_plans_again(monkeypatch):
    """Free slots, gold, and a shop that can only lose: rerolling is worth it."""
    ghosts = pool_of((1, Team("g", [Pet("Fish", 1, 2)])))
    env = SapEnv()
    env.reset(seed=0)
    env.game.store.pet_slots = [Pet("Fish", 0, 1) for _ in range(3)]
    env.game.store.item_slots = []
    bot = SearchBot(ghosts=ghosts, k_ghosts=1)
    plans = []
    real_plan = bot.plan
    monkeypatch.setattr(bot, "plan", lambda *a, **k: plans.append(real_plan(*a, **k)) or plans[-1])
    while env.game.round == 1:
        env.step(bot.act(env, None, env.action_masks()))
    assert plans[0].actions[-1] == REROLL
    assert len(plans) >= 2


def test_budget_stops_the_search_but_still_gives_a_legal_turn():
    bot = SearchBot(budget_ms=0.001)
    env = SapEnv()
    obs, info = env.reset(seed=1)
    bot.reset()
    while env.game.round == 1:
        action = bot.act(env, obs, info["action_mask"])
        assert info["action_mask"][action]
        obs, _, _, _, info = env.step(action)
    assert len(env.game.team) >= 3  # out of time: it shops like greedy instead of passing


def test_plan_respects_the_action_limit():
    env = SapEnv()
    env.reset(seed=2)
    assert len(SearchBot(**SMALL).plan(env.game, max_actions=1).actions) <= 1


def test_bad_options_are_rejected():
    with pytest.raises(ValueError, match="at least"):
        SearchBot(beam=0)


# --- the hooks of a guided search ------------------------------------------------------------------
# (env seed, round reached by the greedy bot, small settings?) -> the plan and its score, recorded before
# SearchBot had hooks. They change only with the engine, bench-v1 or the search itself.
PLANS = {
    (0, 1, True): ((1, 130), 0.0), (0, 4, True): ((75, 14, 20, 0), 0.25), (0, 8, True): ((47, 23, 42, 108), 0.75),
    (1, 4, True): ((15, 76, 4, 73, 0, 42, 104), 1.0), (1, 8, True): ((47, 130), 1.0), (2, 1, True): ((1, 0, 2), 0.0),
    (3, 4, True): ((43, 76, 1, 109), 0.75), (4, 1, True): ((130,), 0.0), (5, 4, True): ((47, 18, 74, 0, 105), 0.75),
    (7, 8, True): ((10, 76, 1, 26, 52, 106, 100), 1.0), (0, 2, False): ((0, 1, 42, 110, 116), 0.78125),
    (0, 6, False): ((43, 15, 3, 47, 116), 0.4375), (1, 6, False): ((72, 42, 3, 48), 0.96875),
}


@pytest.mark.parametrize(("seed", "round_", "small"), PLANS)
def test_unused_hooks_leave_every_plan_as_it_was(seed, round_, small):
    env, greedy = SapEnv(), GreedyBot()
    _, info = env.reset(seed=seed)
    while env.game.round < round_:
        *_, info = env.step(greedy.act(env, None, info["action_mask"]))
    plan = SearchBot(**(SMALL if small else {})).plan(env.game)
    assert (plan.actions, plan.score) == PLANS[seed, round_, small]


def one_pet_shop():
    """Gold for one pet: the Pig has the most stats, the Beaver is the one that beats a 3/6."""
    return game_with([], [Pet("Pig", 1, 12), Pet("Beaver", 6, 4)], credits=3)


def test_an_action_prior_decides_what_the_beam_keeps():
    class Prior(SearchBot):
        def action_prior(self, nodes):
            return [[100.0 if a == buy_pet(1) else 0.0 for a in range(len(ACTIONS))] for _ in nodes]

    ghosts = pool_of((1, Team("g", [Pet("Fish", 3, 6)])))
    assert SearchBot(beam=1, ghosts=ghosts).plan(one_pet_shop()).actions == (buy_pet(0),)  # never sees the Beaver
    plan = Prior(beam=1, ghosts=ghosts).plan(one_pet_shop())
    assert plan.actions == (buy_pet(1),) and plan.score == 1.0


def test_a_leaf_bonus_is_added_to_the_battle_score():
    class LikesBeavers(SearchBot):
        def leaf_bonus(self, nodes):
            return [0.25 * any(p.name == "Beaver" for p in n.game.team) for n in nodes]

    ghosts = pool_of((1, Team("g", [Pet("Fish", 1, 1)])))  # both pets win
    assert SearchBot(ghosts=ghosts).plan(one_pet_shop()).actions == (buy_pet(0),)
    plan = LikesBeavers(ghosts=ghosts).plan(one_pet_shop())
    assert plan.actions == (buy_pet(1),) and plan.score == 1.25


def test_the_scripted_bots_do_not_need_torch():
    code = "import sys; sys.modules['torch'] = None; import agents.baselines; agents.baselines.make_bot('search')"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[2])


# --- CLI ---------------------------------------------------------------------------------------
def test_cli_passes_the_search_options_and_prints_the_speed(tmp_path, capsys):
    path = pool_of((1, Team("g", [Pet("Fish", 3, 6)]))).save(tmp_path / "ghosts.jsonl")
    args = ["--games", "1", "--beam", "2", "--depth", "4", "--k-ghosts", "1", "--ghosts", str(path), "--budget-ms", "50"]
    assert main(["--bot", "search", *args]) == 0
    out = capsys.readouterr().out
    assert "search: 1 games" in out and "actions/sec" in out and "ms per turn" in out


def test_cli_rejects_search_options_for_other_bots(capsys):
    with pytest.raises(SystemExit):
        main(["--bot", "greedy", "--games", "1", "--k-ghosts", "4"])
    assert "--k-ghosts only work with --bot search" in capsys.readouterr().err

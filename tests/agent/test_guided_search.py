"""The search guided by a network (agents/ppo/analysis/guided_search.py)."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.baselines.base import END_TURN, buy_pet  # noqa: E402
from agents.baselines.search import Node, SearchBot, clone_game, state_key  # noqa: E402
from agents.ppo import ActorCritic, play_episode  # noqa: E402
from agents.ppo.analysis.guided_search import GuidedSearchBot  # noqa: E402
from agents.ppo.core.network import MASKED_LOGIT  # noqa: E402
from sap.env import SapEnv  # noqa: E402
from sap.env.actions import ACTIONS  # noqa: E402
from sap.env.observation import N_GLOBAL, OBS_SIZE, SPECIES  # noqa: E402
from sap.game import Game  # noqa: E402
from sap.ghosts import Ghost, GhostPool  # noqa: E402
from sap.pets import Pet  # noqa: E402
from sap.team import Team  # noqa: E402

SMALL = dict(beam=3, depth=5, k_ghosts=4)
BEAVER = N_GLOBAL + 1 + SPECIES.index("Beaver")  # its one-hot in the first team slot


class Stub(torch.nn.Module):
    """A network with one favourite action and V = beaver if a Beaver leads the team, else `other`."""

    def __init__(self, favourite: int = END_TURN, logit: float = 0.0, beaver: float = 0.0, other: float = 0.0):
        super().__init__()
        self.device_marker = torch.nn.Parameter(torch.zeros(1))
        self.favourite, self.logit, self.beaver, self.other = favourite, logit, beaver, other
        self.batches: list[torch.Tensor] = []

    def distribution(self, obs, mask):
        self.batches.append(obs)
        logits = torch.zeros(len(obs), len(ACTIONS))
        logits[:, self.favourite] = self.logit
        logits = torch.where(mask, logits, torch.full_like(logits, MASKED_LOGIT))
        return torch.distributions.Categorical(logits=logits), torch.where(obs[:, BEAVER] > 0, self.beaver, self.other)


def net(seed: int = 0) -> ActorCritic:
    torch.manual_seed(seed)
    return ActorCritic(OBS_SIZE, len(ACTIONS), hidden=(16,))


def ghosts_of(*pets: Pet) -> GhostPool:
    pool = GhostPool()
    pool.add([Ghost(Team("g", list(pets)), 1)], random.Random(0), frozen=True)
    return pool


def one_pet_shop() -> Game:
    """Gold for one pet: the Pig has the most stats, the Beaver is the one that beats a 3/6."""
    game = Game(seed=0)
    game.start("Agent")
    game.store.pet_slots, game.store.item_slots, game.store.credits = [Pet("Pig", 1, 12), Pet("Beaver", 6, 4)], [], 3
    return game


# --- what the network changes ------------------------------------------------------------------------
def test_a_strong_prior_gets_its_action_into_the_beam():
    kw = dict(beam=1, ghosts=ghosts_of(Pet("Fish", 3, 6)), value_weight=0)
    sure = Stub(favourite=buy_pet(1), logit=20.0)
    assert GuidedSearchBot(Stub(), **kw).plan(one_pet_shop()).actions == (buy_pet(0),)
    assert GuidedSearchBot(sure, prior_weight=10, **kw).plan(one_pet_shop()).actions == (buy_pet(1),)
    assert GuidedSearchBot(sure, prior_weight=0, **kw).plan(one_pet_shop()).actions == (buy_pet(0),)
    # sure of the loser: the battles still have the last word once the beam is wide enough to see both
    wrong = Stub(favourite=buy_pet(0), logit=20.0)
    assert GuidedSearchBot(wrong, **{**kw, "beam": 4}).plan(one_pet_shop()).actions == (buy_pet(1),)


def test_a_strong_value_decides_between_teams_that_fight_equally_well():
    kw = dict(ghosts=ghosts_of(Pet("Fish", 1, 1)), prior_weight=0)  # both pets win
    assert GuidedSearchBot(Stub(), **kw).plan(one_pet_shop()).actions == (buy_pet(0),)
    plan = GuidedSearchBot(Stub(beaver=3.4, other=3.0), value_weight=0.5, **kw).plan(one_pet_shop())
    assert plan.actions == (buy_pet(1),)
    assert plan.score == pytest.approx(1.0 + 0.5 * 0.4)  # V counts as the difference to the plan's start


def test_the_value_is_scaled_and_clipped():
    kw = dict(ghosts=ghosts_of(Pet("Fish", 1, 1)), prior_weight=0, value_weight=0.5)
    score = lambda **more: GuidedSearchBot(Stub(beaver=9.0), **kw, **more).plan(one_pet_shop()).score  # noqa: E731
    assert score() == pytest.approx(1.5)                                    # 9 counts as value_clip = 1
    assert score(value_scale=10.0, value_clip=5.0) == pytest.approx(1.45)   # a win pays 10: 0.9 of a battle


def test_the_prior_is_bounded_however_sure_the_policy_is():
    bot = GuidedSearchBot(Stub(favourite=END_TURN, logit=1e6), explore=0.1)
    env = SapEnv()
    _, info = env.reset(seed=0)
    legal = info["action_mask"]
    prior = bot.action_prior([Node(env.game, (), ())])[0]
    assert np.isfinite(prior).all()
    assert prior[legal].min() == pytest.approx(np.log(0.1 / legal.sum()))


def test_without_weights_it_is_the_search_bot():
    for seed in range(3):
        env = SapEnv()
        env.reset(seed=seed)
        model = Stub()
        bot = GuidedSearchBot(model, prior_weight=0, value_weight=0, **SMALL)
        assert bot.plan(env.game) == SearchBot(**SMALL).plan(env.game)
        assert not model.batches  # and costs no forward pass


# --- what the network sees --------------------------------------------------------------------------
def test_planned_copies_are_encoded_as_the_env_will_show_them():
    """Follow a plan of purchases: the observation of each planned state is the real one."""
    env = SapEnv(max_shop_actions=7, max_rounds=9)
    obs, info = env.reset(seed=0)
    obs, *_, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))  # one shop action already used
    bot = GuidedSearchBot(Stub(), **SMALL)
    bot.act(env, obs, info["action_mask"])
    node = Node(clone_game(env.game, random.Random(0)), (), (state_key(env.game),), env.last_action)
    for action in (buy_pet(1), buy_pet(2)):
        assert np.array_equal(bot._observation(node), obs)
        assert np.array_equal(bot._ask([node])[2][0], info["action_mask"])
        node = node.child(action, random.Random(0))
        obs, *_, info = env.step(action)
    assert np.array_equal(bot._observation(node), obs)


def test_the_network_is_asked_in_batches():
    env = SapEnv()
    env.reset(seed=1)
    model = Stub()
    GuidedSearchBot(model, beam=8, depth=5, k_ghosts=2).plan(env.game)
    assert max(len(b) for b in model.batches) > 8
    # the start, one per level, the candidates, at most 2 x 3 lineup steps and 3 states to reroll from
    assert len(model.batches) <= 1 + 5 + 1 + 6 + 3


# --- playing ------------------------------------------------------------------------------------------
def test_it_plays_legally_and_the_same_every_time():
    def actions(bot, seed):
        steps = play_episode(bot, SapEnv(max_rounds=4), seed=seed, record_frames=False).steps
        assert not any(s.invalid for s in steps)
        return [s.action for s in steps]

    bot = GuidedSearchBot(net(), **SMALL)
    first = [actions(bot, seed) for seed in range(3)]
    assert [actions(GuidedSearchBot(net(), **SMALL), seed) for seed in range(3)] == first
    assert actions(bot, 0) == first[0]


def test_the_plan_does_not_depend_on_the_real_rng():
    env = SapEnv()
    env.reset(seed=5)
    plan = GuidedSearchBot(net(), **SMALL).plan(env.game)
    env.game.rng.seed(999)
    state = env.game.rng.getstate()
    assert GuidedSearchBot(net(), **SMALL).plan(env.game) == plan
    assert env.game.rng.getstate() == state


def test_out_of_time_it_still_takes_a_legal_turn():
    env = SapEnv()
    obs, info = env.reset(seed=1)
    bot = GuidedSearchBot(net(), budget_ms=0.001)
    bot.reset()
    while env.game.round == 1:
        action = bot.act(env, obs, info["action_mask"])
        assert info["action_mask"][action]
        obs, *_, info = env.step(action)
    assert len(env.game.team) >= 3


@pytest.mark.parametrize("bad", [{"prior_weight": -1}, {"explore": 0}, {"value_scale": 0}, {"value_clip": -1}, {"beam": 0}])
def test_bad_options_are_rejected(bad):
    with pytest.raises(ValueError):
        GuidedSearchBot(net(), **bad)

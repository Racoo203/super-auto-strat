"""PFSP win-rate table and sampling entropy (agents/ppo/selfplay/pfsp.py)."""

import math
import random

import numpy as np
import pytest

from agents.ppo.config import SelfPlayConfig
from agents.ppo.core.tracking import Battle
from agents.ppo.selfplay.pfsp import WinRateTable, pfsp_entropy, source_probs
from sap.ghosts import IMPORTED_SOURCE, PFSP_PRIOR, RANDOM_SOURCE, Ghost, GhostPool
from sap.pets import make_pet
from sap.team import Team


def ghost(rnd, source):
    return Ghost(Team("T", [make_pet("Ant")]), rnd, source)


def test_ema_moves_toward_each_battles_score():
    t = WinRateTable(ema=0.5)
    assert t.update(0, 1, 3, "win")
    assert t.rates[(0, 1, "r1-4")] == pytest.approx(PFSP_PRIOR + 0.5 * (1 - PFSP_PRIOR))  # 0.75
    t.update(0, 1, 2, "loss")
    assert t.rates[(0, 1, "r1-4")] == pytest.approx(0.375)
    t.update(0, 1, 4, "draw")
    assert t.rates[(0, 1, "r1-4")] == pytest.approx(0.4375)
    t.update(0, 1, 9, "win")  # another bucket, starts from the prior
    assert t.rates[(0, 1, "r9+")] == pytest.approx(0.75)


def test_random_teams_and_unknown_outcomes_are_not_counted():
    t = WinRateTable()
    assert not t.update(0, RANDOM_SOURCE, 1, "win")
    assert not t.update(0, 1, 1, "")
    assert t.rates == {}


def test_update_battles_uses_each_seats_policy_and_rates_for_groups_by_bucket():
    t = WinRateTable(ema=1.0)
    seats = np.array([0, 1, 0, 1])
    battles = [Battle(0, 1, 2, "win"), Battle(1, 0, 6, "loss"), Battle(2, IMPORTED_SOURCE, 7, "draw"),
               Battle(3, RANDOM_SOURCE, 1, "win")]
    assert t.update_battles(battles, seats) == 3
    assert t.rates_for(0) == {"r1-4": {1: 1.0}, "r5-8": {IMPORTED_SOURCE: 0.5}}
    assert t.rates_for(1) == {"r5-8": {0: 0.0}}
    assert t.rates_for(2) == {}


def test_table_round_trips_through_json(tmp_path):
    t = WinRateTable(ema=0.2)
    t.update(1, 0, 5, "win")
    t.update(0, IMPORTED_SOURCE, 12, "loss")
    back = WinRateTable.load(t.save(tmp_path / "pfsp.json"))
    assert back.rates == t.rates and back.ema == 0.2
    assert WinRateTable.load(tmp_path / "pfsp.json", ema=0.1).ema == 0.1
    with pytest.raises(ValueError):
        WinRateTable(ema=0.0)


def two_source_pool():
    """Round 2: three ghosts of source 1, one of source 2; round 6: one of source 1; plus a frozen import."""
    pool = GhostPool()
    rng = random.Random(0)
    pool.add([ghost(2, 1), ghost(2, 1), ghost(2, 1), ghost(2, 2), ghost(6, 1)], rng)
    pool.add([ghost(2, IMPORTED_SOURCE)], rng, frozen=True)
    return pool


def test_source_probs_uniform_follows_ghost_counts_and_pfsp_follows_the_weights():
    pool = two_source_pool()
    uniform = SelfPlayConfig(n_policies=3)
    assert source_probs(pool, 0, 3, uniform, "r1-4") == {1: 0.75, 2: 0.25}  # frozen imports left out
    assert source_probs(pool, 1, 3, uniform, "r1-4") == {2: 1.0}              # "others": not its own
    assert source_probs(pool, 0, 3, uniform, "r9+") == {}
    t = WinRateTable(ema=1.0)
    t.update(0, 1, 1, "win")  # policy 0 always beats source 1 in rounds 1-4
    pfsp = SelfPlayConfig(n_policies=3, sampling="pfsp", pfsp_power=2.0)
    assert source_probs(pool, 0, 3, pfsp, "r1-4", t) == {1: 0.0, 2: 1.0}
    assert source_probs(pool, 0, 3, pfsp, "r1-4") == {1: 0.5, 2: 0.5}         # no table: the prior


def test_pfsp_entropy():
    pool = two_source_pool()
    uniform = SelfPlayConfig(n_policies=3)
    # policy 0: r1-4 {.75, .25}, r5-8 {1}; policy 1: r1-4 {2: 1}; policy 2: r1-4 {1: 1}, r5-8 {1: 1}
    h = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert pfsp_entropy(pool, None, 3, uniform) == pytest.approx(h / 5)
    pfsp = SelfPlayConfig(n_policies=3, sampling="pfsp")
    assert pfsp_entropy(pool, WinRateTable(), 3, pfsp) == pytest.approx(math.log(2) / 5)  # prior: equal
    single = SelfPlayConfig(sampling="pfsp")
    assert pfsp_entropy(pool, WinRateTable(), 1, single) == pytest.approx(math.log(2) / 2)
    assert math.isnan(pfsp_entropy(GhostPool(), None, 1, single))

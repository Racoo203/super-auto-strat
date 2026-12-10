"""Food parity: the shop's food pool per tier against the pinned wiki reference
(sap/data/reference/turtle_2026-12_food.csv). Known differences are strict xfails."""

import pytest

from sap.items import ITEM_POOL, items_up_to_tier
from tests.parity.reference import FOODS

FOOD_POOL_MISMATCHES: dict[int, str] = {}  # tier -> reason; none since engine/turtle-fidelity


def test_reference_lists_eighteen_foods():
    assert len(FOODS) == 18
    assert {f.tier for f in FOODS} == {1, 2, 3, 4, 5, 6}


@pytest.mark.parametrize(
    "tier",
    [
        pytest.param(t, id=f"tier{t}",
                     marks=[pytest.mark.xfail(strict=True, reason=FOOD_POOL_MISMATCHES[t])]
                     if t in FOOD_POOL_MISMATCHES else [])
        for t in range(1, 7)
    ],
)
def test_food_pool(tier):
    engine = set(items_up_to_tier(tier)) - set(items_up_to_tier(tier - 1))
    assert engine == {f.food for f in FOODS if f.tier == tier}


@pytest.mark.parametrize("name", sorted(f.food for f in FOODS if f.food in ITEM_POOL))
def test_food_tier(name):
    """Every reference food the engine has sits at the same tier."""
    ref = next(f for f in FOODS if f.food == name)
    assert ITEM_POOL[name].tier == ref.tier

"""Pet parity: the engine against the pinned wiki reference (sap/data/reference/turtle_2026-12.csv).

Every known difference is a strict xfail: when a fix lands, the test passes, pytest reports XPASS
as a failure, and the marker has to be removed (and the row in docs/fidelity.md closed).
"""

import pytest

from sap.events import ABILITIES
from sap.pets import PET_POOL, pets_up_to_tier
from tests.parity.probes import PROBES
from tests.parity.reference import PET_NAMES, PETS_BY_LEVEL

# --- known mismatches ------------------------------------------------------------------------------
# pet -> reason. Base stats (tier/attack/health) are compared against PET_POOL (sap/data/pets.csv).
BASE_STAT_MISMATCHES = {
    "Duck": "health 3, wiki 2 (0.40)",
    "Otter": "health 3, wiki 4 (0.40)",
    "Pigeon": "health 1, wiki 2 (0.46)",
    "Kangaroo": "health 3, wiki 2 (0.40)",
    "Snail": "health 2, wiki 3 (0.46)",
    "Worm": "health 3, wiki 4 (0.43)",
    "Camel": "health 4, wiki 3 (0.40)",
    "Hippo": "health 5, wiki 7 (infobox; History says 4/6)",
    "Penguin": "attack 1, wiki 2 (0.40)",
    "Armadillo": "2/6, wiki 4/8 (0.44)",
    "Rhino": "health 9, wiki 7 (0.35)",
    "Scorpion": "health 1, wiki 3 (0.46)",
    "Dragon": "attack 6, wiki 3",
    "Fly": "5/5, wiki 4/4 (0.35)",
    "Snake": "6/6, wiki 8/3 (0.35)",
    "Wolverine": "health 4, wiki 7 (0.37)",
}

# pet -> reason. The engine's trigger labels (sap/events.py Trigger) against the wiki's.
TRIGGER_MISMATCHES = {
    "Giraffe": "engine End turn, wiki Start of turn (0.35)",
    "Penguin": "engine End turn, wiki Start of turn (0.40)",
}

# The wiki's trigger wording -> the engine's Trigger label, where they name the same moment.
TRIGGER_ALIASES = {
    "Level-up": "Level up",
    "Tier 1 friend bought": "Friend bought",  # Dragon checks the tier itself
    "Four friends hurt": "Friend hurt",  # Wolverine counts to four itself
}


def _param(name, mismatches):
    reason = mismatches.get(name)
    marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
    return pytest.param(name, marks=marks, id=name)


# --- pool ------------------------------------------------------------------------------------------
def test_pool_matches_reference():
    """The shop pool is the wiki's 60 pets. Sloth exists only as a rare spawn (sap/pets.py RARE_PETS)."""
    assert set(pets_up_to_tier(6)) == set(PET_NAMES)
    assert set(PET_POOL) - set(PET_NAMES) == {"Sloth"}


def test_every_reference_pet_is_in_the_engine():
    assert set(PET_NAMES) <= set(PET_POOL)


def test_reference_has_three_levels_per_pet():
    assert all((name, lv) in PETS_BY_LEVEL for name in PET_NAMES for lv in (1, 2, 3))
    assert len(PET_NAMES) == 60


# --- base stats ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [_param(n, BASE_STAT_MISMATCHES) for n in PET_NAMES])
def test_base_stats(name):
    ref, spec = PETS_BY_LEVEL[(name, 1)], PET_POOL[name]
    assert (spec.tier, spec.attack, spec.health) == (ref.tier, ref.attack, ref.health)


# --- triggers --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [_param(n, TRIGGER_MISMATCHES) for n in PET_NAMES])
def test_trigger(name):
    want = PETS_BY_LEVEL[(name, 1)].trigger
    have = {ab.trigger.label for ab in ABILITIES[name]}
    assert TRIGGER_ALIASES.get(want, want) in have


# --- ability numbers, per level ---------------------------------------------------------------------
# (pet, level) -> reason: the engine's number differs from the wiki's at that level.
_ALL_LEVELS = {
    "Bison": "gains +L attack, wiki +2L (0.46)",
    "Crab": "sets health to 50L% of the healthiest friend, wiki gains 25L% of it (0.40)",
    "Dragon": "no limit, wiki works 4 times per turn (0.44)",
    "Hippo": "no limit, wiki works 3 times per battle (0.35)",
    "Peacock": "gains +4L attack, wiki +3L (0.35)",
    "Rabbit": "works 4 times per turn, wiki 3 (0.40)",
    "Snail": "gives all friends +L health, wiki the three nearest friends ahead +L attack",
    "Snake": "no limit, wiki works 5 times per turn (0.44)",
    "Wolverine": "removes 2L health, wiki 3L",
}
ABILITY_MISMATCHES: dict[tuple[str, int], str] = {
    **{(name, lv): reason for name, reason in _ALL_LEVELS.items() for lv in (1, 2, 3)},
    ("Ox", 2): "gains +L attack, wiki +1 at every level",
    ("Ox", 3): "gains +L attack, wiki +1 at every level",
}


def test_every_reference_pet_has_a_probe():
    assert set(PROBES) == set(PET_NAMES)


def expected(name: str, level: int) -> dict:
    ref = PETS_BY_LEVEL[(name, level)]
    return ref.numbers | ({"uses": ref.uses_limit} if ref.uses_limit else {})


@pytest.mark.parametrize(
    "name, level",
    [
        pytest.param(name, lv, id=f"{name}-L{lv}",
                     marks=[pytest.mark.xfail(strict=True, reason=ABILITY_MISMATCHES[(name, lv)])]
                     if (name, lv) in ABILITY_MISMATCHES else [])
        for name in PET_NAMES
        for lv in (1, 2, 3)
    ],
)
def test_ability_numbers(name, level):
    assert PROBES[name](level) == expected(name, level)

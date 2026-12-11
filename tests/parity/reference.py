"""Load the pinned wiki reference (sap/data/reference/) and build small engine scenarios.

The reference is data only; the engine never reads it. See sap/data/reference/README.md for the
columns and the `numbers` keys.
"""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import sap.abilities  # noqa: F401  (registers pet abilities)
from sap.events import Context
from sap.perks import PERKS
from sap.pets import PET_POOL, Pet, make_pet
from sap.store import Store
from sap.team import Team

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "sap" / "data" / "reference"
PET_REFERENCE = REFERENCE_DIR / "turtle_2026-12.csv"
FOOD_REFERENCE = REFERENCE_DIR / "turtle_2026-12_food.csv"


def parse_numbers(text: str) -> dict[str, int]:
    """'attack_gain=3;health_gain=0' -> {'attack_gain': 3, 'health_gain': 0}."""
    return {k: int(v) for k, v in (part.split("=") for part in text.split(";") if part)}


@dataclass(frozen=True)
class PetRef:
    pet: str
    tier: int
    attack: int
    health: int
    level: int
    trigger: str
    numbers: dict
    uses_limit: int | None
    limit_scope: str
    source_url: str
    notes: str


@dataclass(frozen=True)
class FoodRef:
    food: str
    tier: int
    cost: int
    effect: str
    numbers: dict
    source_url: str
    notes: str


def load_pet_reference(path: Path = PET_REFERENCE) -> list[PetRef]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            PetRef(
                pet=r["pet"], tier=int(r["tier"]), attack=int(r["attack"]), health=int(r["health"]),
                level=int(r["level"]), trigger=r["trigger"], numbers=parse_numbers(r["numbers"]),
                uses_limit=int(r["uses_limit"]) if r["uses_limit"] else None,
                limit_scope=r["limit_scope"], source_url=r["source_url"], notes=r["notes"],
            )
            for r in csv.DictReader(f)
        ]


def load_food_reference(path: Path = FOOD_REFERENCE) -> list[FoodRef]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            FoodRef(food=r["food"], tier=int(r["tier"]), cost=int(r["cost"]), effect=r["effect"],
                    numbers=parse_numbers(r["numbers"]), source_url=r["source_url"], notes=r["notes"])
            for r in csv.DictReader(f)
        ]


PETS = load_pet_reference()
FOODS = load_food_reference()
PETS_BY_LEVEL = {(r.pet, r.level): r for r in PETS}
PET_NAMES = sorted({r.pet for r in PETS})


# --- scenario helpers (same shapes as tests/engine/test_abilities.py) ------------------------------
def P(name: str, a: int, h: int, level: int = 1, perk: str | None = None) -> Pet:
    """A pet with `name`'s ability (if it has one), at `level`, with explicit stats."""
    pet = make_pet(name, level) if name in PET_POOL else Pet(name, a, h)
    pet.base_attack, pet.base_health = a, h
    pet.perk = PERKS[perk] if perk else None
    return pet


def dummy(a: int = 1, h: int = 20, perk: str | None = None) -> Pet:
    """A pet with no ability. Health stays below MAX_STAT (50) so health buffs show."""
    return P("Dummy", a, h, perk=perk)


def shop_ctx(pets: list[Pet], seed: int = 0) -> tuple[Context, Team, Store]:
    """A store context for one team: what Store.run builds for a shop action."""
    store = Store(random.Random(seed))
    store.new_visit()
    team = Team("T", pets)
    return Context([team], store.rng, store=store), team, store


def battle_ctx(mine: list[Pet], theirs: list[Pet], seed: int = 0) -> tuple[Context, Team, Team]:
    """A battle context for two teams, as sap.battle.fight builds it (no copies)."""
    a, b = Team("A", mine), Team("B", theirs)
    return Context([a, b], random.Random(seed)), a, b

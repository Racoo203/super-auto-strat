"""Freezing, slot growth by round, the level-up reward pair and the rare Sloth.

Mosquito is the filler pet: tier 1, and its ability only acts in battle."""

import random

import pytest

from sap import config
from sap.errors import ActionError
from sap.game import Game
from sap.pets import RARE_PETS, make_pet, pets_up_to_tier
from sap.store import Store
from sap.team import Team


def new_store(round_number=1, seed=0):
    store = Store(random.Random(seed))
    store.round = round_number
    store.max_tier = config.max_tier_for_round(round_number)
    store.new_visit()
    return store


# --- slot growth ----------------------------------------------------------------
@pytest.mark.parametrize("rnd, pets, items", [(1, 3, 1), (2, 3, 1), (3, 3, 2), (5, 4, 2), (8, 4, 2), (9, 5, 2), (20, 5, 2)])
def test_shop_slots_grow_with_rounds(rnd, pets, items):
    store = new_store(rnd)
    assert (len(store.pet_slots), len(store.item_slots)) == (pets, items)


def test_game_passes_round_to_store():
    game = Game(seed=0)
    game.start("T")
    for _ in range(4):
        game.end_turn()
    assert game.round == 5 and len(game.store.pet_slots) == 4


# --- freezing ---------------------------------------------------------------------
def test_frozen_pet_and_item_survive_reroll():
    store = new_store(3)
    pet, item = store.pet_slots[1], store.item_slots[1]
    assert store.freeze_pet(1) and store.freeze_item(1)
    store.reroll()
    assert store.pet_slots[0] is pet and store.item_slots[0] is item  # moved to the front
    assert len(store.pet_slots) == 3 and len(store.item_slots) == 2
    assert store.is_frozen(pet) and store.is_frozen(item)


def test_frozen_slots_survive_into_next_round():
    game = Game(seed=1)
    game.start("T")
    pet = game.store.pet_slots[2]
    game.freeze_pet(2)
    game.end_turn()
    assert game.store.pet_slots[0] is pet


def test_unfreeze_toggles_back():
    store = new_store()
    pet = store.pet_slots[0]
    assert store.freeze_pet(0) is True
    assert store.freeze_pet(0) is False
    store.reroll()
    assert all(p is not pet for p in store.pet_slots)


def test_buying_a_frozen_pet_clears_the_freeze():
    store, team = new_store(), Team("T")
    pet = store.pet_slots[0]
    store.freeze_pet(0)
    store.buy_pet(0, team)
    assert not store.is_frozen(pet)
    store.reroll()
    assert len(store.pet_slots) == 3


def test_cannot_freeze_a_sold_slot():
    store, team = new_store(), Team("T")
    store.buy_pet(0, team)
    with pytest.raises(ActionError):
        store.freeze_pet(0)


def test_frozen_pet_keeps_its_shop_buffs():
    store, team = new_store(), Team("T", [make_pet("Duck")])
    store.freeze_pet(0)
    store.sell(team, 0)  # Duck: shop pets +1 health
    health = store.pet_slots[0].health
    store.reroll()
    assert store.pet_slots[0].health == health


# --- level-up reward: two linked pets ----------------------------------------------------
def level_up_by_combining(store):
    """Level a Mosquito up in the shop (combine), which earns the level-up reward."""
    team = Team("T", [make_pet("Mosquito"), make_pet("Mosquito")])
    team[0].xp = 1
    store.combine(team, 1, 0)
    assert team[0].level == 2
    return team


def test_level_up_offers_two_linked_pets_from_the_next_tier():
    store = new_store(1)
    team = Team("T", [make_pet("Mosquito")])
    team[0].xp = 1
    store.pet_slots[0] = make_pet("Mosquito")
    store.buy_pet(0, team, target=0)
    assert team[0].level == 2
    first, second = store.pet_slots[:2]  # inserted at the left of the shop
    assert len(store.pet_slots) == 5 and store.pet_slots[2] is None
    assert first.tier == second.tier == 2 and first.name != second.name
    assert store.links == {first: second, second: first}
    assert any("Level-up reward" in line for line in store.log)


def test_level_up_reward_caps_at_tier_6():
    store = new_store(11)
    level_up_by_combining(store)
    assert store.pet_slots[0].tier == store.pet_slots[1].tier == 6


def test_level_up_via_chocolate_also_offers_the_pair():
    store = new_store(9)
    team = Team("T", [make_pet("Mosquito")])
    team[0].xp = 1
    store.stock("Chocolate", 3)
    store.buy_item(len(store.item_slots) - 1, team, 0)
    assert len(store.pet_slots) == 7 and len(store.links) == 2


def test_no_reward_for_stacking_without_level_up():
    store = new_store(1)
    team = Team("T", [make_pet("Mosquito"), make_pet("Mosquito")])
    store.combine(team, 1, 0)
    assert len(store.pet_slots) == 3 and not store.links


def test_no_reward_when_two_level_2_pets_combine():
    store = new_store(1)
    team = Team("T", [make_pet("Mosquito"), make_pet("Mosquito")])
    team[0].xp = team[1].xp = 2
    store.combine(team, 1, 0)
    assert team[0].level == 3 and not store.links and len(store.pet_slots) == 3


def test_level_2_plus_level_1_reaching_level_3_still_earns_the_reward():
    store = new_store(1)
    team = Team("T", [make_pet("Mosquito"), make_pet("Mosquito")])
    team[0].xp, team[1].xp = 4, 0
    store.combine(team, 1, 0)
    assert team[0].level == 3 and len(store.links) == 2


def test_buying_one_linked_pet_removes_the_other():
    store = new_store(1)
    level_up_by_combining(store)
    first, second = store.pet_slots[:2]
    bought = store.buy_pet(1, Team("U"))
    assert bought is second and store.pet_slots[:2] == [None, None]
    assert not store.links and first not in store.frozen
    assert any(f"{first.name} leaves the shop" in line for line in store.log)


def test_linked_pets_cost_the_normal_price():
    store = new_store(1)
    level_up_by_combining(store)
    credits = store.credits
    store.buy_pet(0, Team("U"))
    assert store.credits == credits - config.PET_COST


def test_freezing_a_linked_pet_freezes_its_partner():
    store = new_store(1)
    level_up_by_combining(store)
    first, second = store.pet_slots[:2]
    assert store.freeze_pet(1) is True
    assert store.is_frozen(first) and store.is_frozen(second)
    store.reroll()
    assert store.pet_slots[:2] == [first, second] and store.links[first] is second
    assert store.freeze_pet(0) is False
    assert not store.is_frozen(first) and not store.is_frozen(second)


def test_reroll_discards_an_unfrozen_pair():
    store = new_store(1)
    level_up_by_combining(store)
    pair = store.pet_slots[:2]
    store.reroll()
    assert not store.links and all(p not in pair for p in store.pet_slots)
    assert len(store.pet_slots) == 3


def test_reward_pets_get_the_canned_food_bonus():
    store = new_store(1)
    store.add_pet_bonus(1, 2)
    level_up_by_combining(store)
    first = store.pet_slots[0]
    assert first.attack == make_pet(first.name).attack + 1


def test_sold_slots_make_room_for_the_pair():
    store = new_store(9)  # 5 slots
    store.pet_slots += [make_pet("Mosquito"), None]  # 7: full, one sold
    store.pet_slots[1] = None
    level_up_by_combining(store)
    assert len(store.pet_slots) == config.MAX_STORE_PET_SLOTS and len(store.links) == 2


def test_no_reward_when_the_shop_has_no_room():
    store = new_store(9)
    store.pet_slots += [make_pet("Mosquito"), make_pet("Mosquito")]  # 7, none sold
    before = list(store.pet_slots)
    level_up_by_combining(store)
    assert store.pet_slots == before and not store.links
    assert any("reward lost" in line for line in store.log)


# --- rare Sloth -------------------------------------------------------------------------
def test_sloth_is_not_in_the_normal_shop_pool():
    assert "Sloth" in RARE_PETS and "Sloth" not in pets_up_to_tier(6)
    assert make_pet("Sloth").tier == 1  # still a pet the engine can build


def test_sloth_takes_the_leftmost_unfrozen_slot(monkeypatch):
    store = new_store(3)
    frozen = store.pet_slots[2]
    store.freeze_pet(2)
    monkeypatch.setattr(config, "SLOTH_CHANCE", 1.0)
    store.reroll()
    assert store.pet_slots[0] is frozen
    assert [p.name for p in store.pet_slots].count("Sloth") == 1 and store.pet_slots[1].name == "Sloth"


def test_sloth_gets_canned_food_bonus(monkeypatch):
    store = new_store()
    store.add_pet_bonus(1, 1)
    monkeypatch.setattr(config, "SLOTH_CHANCE", 1.0)
    store.reroll()
    assert (store.pet_slots[0].name, store.pet_slots[0].attack) == ("Sloth", 2)


def test_no_sloth_when_every_slot_is_frozen(monkeypatch):
    store = new_store()
    for i in range(3):
        store.freeze_pet(i)
    monkeypatch.setattr(config, "SLOTH_CHANCE", 1.0)
    store.reroll()
    assert all(p.name != "Sloth" for p in store.pet_slots)


def test_sloth_never_rolls_at_chance_zero(monkeypatch):
    monkeypatch.setattr(config, "SLOTH_CHANCE", 0.0)
    store = new_store(11)
    for _ in range(300):
        store.credits = 1
        store.reroll()
        assert all(p.name != "Sloth" for p in store.pet_slots)

"""The terminal UI's level-up reward path, driven through do_action with scripted input."""

from sap import cli
from sap.env.render import render_frame
from sap.game import Game
from sap.pets import make_pet


def scripted_input(monkeypatch, *answers):
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(replies))


def game_with_reward_pair():
    game = Game(seed=0)
    game.start("T")
    game.team.add(make_pet("Mosquito"))
    game.team.add(make_pet("Mosquito"))
    game.team[0].xp = 1
    game.combine(1, 0)  # level 2: the shop now offers two linked tier-2 pets
    assert len(game.store.links) == 2
    return game


def test_store_display_marks_the_linked_pets():
    game = game_with_reward_pair()
    lines = str(game.store).splitlines()
    assert sum("~LINKED~" in line and "]" in line for line in lines) == 2
    assert any("buying one removes its partner" in line for line in lines)


def test_buying_a_linked_pet_in_the_cli_removes_its_partner(monkeypatch):
    game = game_with_reward_pair()
    first, second = game.store.pet_slots[:2]
    scripted_input(monkeypatch, "2")  # pet slot 2, no stacking question (new species)
    msg = cli.do_action(game, "1")
    assert msg == f"Bought {second} (level-up reward; its linked partner left the shop)."
    assert game.team.pets[-1] is second and game.store.pet_slots[:2] == [None, None]
    assert not game.store.links and "~LINKED~" not in str(game.store)


def test_renderer_shows_the_linked_pets():
    frame = render_frame(game_with_reward_pair())
    assert sum("]" in line and "~LINKED~" in line for line in frame.splitlines()) == 2 and "removes its partner" in frame

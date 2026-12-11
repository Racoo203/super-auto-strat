import copy

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from sap.env import ACTIONS, ENV_ID, OBS_SIZE, SapEnv, apply_action, undoes_last  # noqa: E402
from sap.errors import ActionError  # noqa: E402


def test_passes_gymnasium_env_checker():
    check_env(SapEnv(), skip_render_check=True)


def test_registered_and_makeable():
    env = gym.make(ENV_ID)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_SIZE,) and info["action_mask"].shape == (len(ACTIONS),)


def test_reset_is_reproducible_with_seed():
    a, _ = SapEnv().reset(seed=42)
    b, _ = SapEnv().reset(seed=42)
    assert np.array_equal(a, b)


def test_illegal_action_is_penalised_and_changes_nothing():
    env = SapEnv()
    obs, info = env.reset(seed=0)
    sell_first = ACTIONS.index(("sell", 0, None))  # empty team: illegal
    assert not info["action_mask"][sell_first]
    obs2, reward, *_ , info2 = env.step(sell_first)
    assert reward == env.invalid_action_penalty and info2["invalid_action"]
    assert np.array_equal(np.delete(obs, 5), np.delete(obs2, 5))  # only the action counter moved


def test_end_turn_gives_battle_reward():
    env = SapEnv()
    env.reset(seed=0)
    _, reward, *_ , info = env.step(ACTIONS.index(("end_turn", None, None)))
    assert info["battle"] == "loss" and reward == -1.0  # empty team loses


def test_round_ends_after_max_shop_actions():
    env = SapEnv(max_shop_actions=3)
    env.reset(seed=0)
    freezes = [ACTIONS.index(("freeze_pet", s, None)) for s in (0, 1, 0)]  # alternate: no undo
    for a in freezes[:2]:
        *_, info = env.step(a)
        assert "forced_end_turn" not in info
    *_, info = env.step(freezes[2])
    assert info["forced_end_turn"] and info["round"] == 2
    assert info["round_end"] and info["round_shop_actions"] == 3


def test_round_end_flag_on_voluntary_end_turn_only():
    env = SapEnv()
    env.reset(seed=0)
    *_, info = env.step(ACTIONS.index(("freeze_pet", 0, None)))
    assert "round_end" not in info
    *_, info = env.step(ACTIONS.index(("end_turn", None, None)))
    assert info["round_end"] and info["round_shop_actions"] == 1 and "forced_end_turn" not in info


def assert_mask_matches_rules(env, mask):
    """Every action the mask allows must succeed, and every one it forbids must be refused."""
    for a in range(len(ACTIONS)):
        if ACTIONS[a][0] == "end_turn":
            continue
        probe = copy.deepcopy(env)
        try:
            apply_action(probe.game, a)
            ok = True
        except ActionError:
            ok = False
        except (IndexError, AttributeError, TypeError):
            ok = False  # slot doesn't exist
        kind, slot, target = ACTIONS[a]
        if ok and kind == "buy_item" and target != 0:
            # untargeted items (Salad Bowl...) are only offered once, as target 0
            ok = env.game.store.item_slots[slot].item.targeted
        ok = ok and not undoes_last(a, env.last_action)  # undo moves are masked on purpose
        assert ok == mask[a], (SapEnv.describe_action(a), ok, mask[a])


@pytest.mark.parametrize("seed", range(3))
def test_mask_matches_the_real_rules(seed):
    env = SapEnv()
    _, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(15):
        assert_mask_matches_rules(env, info["action_mask"])
        _, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
        if term or trunc:
            _, info = env.reset(seed=seed + 100)


def test_mask_matches_the_rules_with_a_level_up_reward_pair():
    env = SapEnv()
    env.reset(seed=0)
    env.game.store.credits = 10
    env.game.store.add_level_up_pair()  # shop: [linked, linked, pet, pet, pet]
    assert_mask_matches_rules(env, env._info()["action_mask"])
    *_, info = env.step(ACTIONS.index(("buy_pet", 0, None)))
    assert env.game.store.pet_slots[1] is None  # the partner left with it
    assert not info["action_mask"][ACTIONS.index(("buy_pet", 1, None))]
    assert not info["action_mask"][ACTIONS.index(("freeze_pet", 1, None))]
    assert_mask_matches_rules(env, info["action_mask"])


def test_random_masked_episodes_terminate():
    env = SapEnv()
    rng = np.random.default_rng(0)
    for ep in range(5):
        _, info = env.reset(seed=ep)
        for steps in range(5000):
            _, _, term, trunc, info = env.step(int(rng.choice(np.flatnonzero(info["action_mask"]))))
            if term or trunc:
                break
        assert term or trunc


def test_render_shows_state():
    env = SapEnv(render_mode="ansi")
    env.reset(seed=0)
    text = env.render()
    assert "Store" in text and "Agent" in text


def test_undo_moves_and_double_freezes_are_masked():
    env = SapEnv()
    env.reset(seed=0)
    env.game.store.credits = 10
    for slot in range(2):  # a bought shop slot stays empty, so buy slots 0 and 1
        env.step(ACTIONS.index(("buy_pet", slot, None)))
    move_01, move_10 = ACTIONS.index(("move", 0, 1)), ACTIONS.index(("move", 1, 0))
    *_, info = env.step(move_01)
    # neighbours: 0->1 is a swap, so both 1->0 and a repeated 0->1 undo it
    assert not info["action_mask"][move_10] and not info["action_mask"][move_01]

    freeze0, freeze1 = ACTIONS.index(("freeze_pet", 2, None)), ACTIONS.index(("freeze_item", 0, None))
    *_, info = env.step(freeze0)
    assert not info["action_mask"][freeze0] and info["action_mask"][freeze1]
    assert info["action_mask"][move_10]  # the move is no longer the last action

    *_, info = env.step(ACTIONS.index(("end_turn", None, None)))
    assert env.last_action is None  # a new round forgets the last action


def test_non_adjacent_move_only_masks_its_reverse():
    env = SapEnv()
    env.reset(seed=0)
    env.game.store.credits = 10
    for slot in range(3):
        env.step(ACTIONS.index(("buy_pet", slot, None)))
    *_, info = env.step(ACTIONS.index(("move", 0, 2)))
    assert not info["action_mask"][ACTIONS.index(("move", 2, 0))]
    assert info["action_mask"][ACTIONS.index(("move", 0, 2))]  # [b,c,a] -> [c,a,b]: a new order


# --- observation ------------------------------------------------------------------------
def test_observation_layout_covers_the_vector():
    from sap.env.observation import observation_layout

    assert max(end for _, end in observation_layout().values()) == OBS_SIZE


def test_observation_fields_add_up_to_the_block_sizes():
    from sap.env.observation import ITEM_BLOCK, N_GLOBAL, OBS_FIELDS, PET_BLOCK

    widths = {block: sum(w for _, w, _ in fields) for block, fields in OBS_FIELDS.items()}
    assert widths == {"globals": N_GLOBAL, "pet": PET_BLOCK, "item": ITEM_BLOCK}


def test_legality_rules_cover_every_action_kind():
    from sap.env.masking import LEGALITY_RULES

    assert set(LEGALITY_RULES) == {kind for kind, _, _ in ACTIONS}


def test_linked_reward_pets_are_flagged_in_the_observation():
    from sap.env.observation import PET_BLOCK, observation_layout

    env = SapEnv()
    obs, _ = env.reset(seed=0)
    start = observation_layout()["shop_pets"][0]
    linked_flag = [start + i * PET_BLOCK + PET_BLOCK - 1 for i in range(7)]
    assert not obs[linked_flag].any()
    env.game.store.add_level_up_pair()
    obs = env._obs()
    assert list(obs[linked_flag]) == [1, 1, 0, 0, 0, 0, 0]

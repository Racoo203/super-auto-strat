# Fidelity to the real game

**Target:** Turtle Pack, as described on [superautopets.wiki.gg](https://superautopets.wiki.gg)
as of 2026-12-09. The engine's pack is set in `sap/config.py:4` (`PACK = "Turtle Pack"`).

The engine is close to the real game but not identical. Each known difference is listed below.
Policies, ghost pools and checkpoints trained on this engine have learned **this** rule set.
Results do not transfer to the real game until these rows are closed.

Status values: **Open** (the engine still differs), **Fixed** (fixed, with the PR named), **Won't fix**
(kept on purpose, with a reason).

| # | Deviation | Real game | Where in the code | Planned fix | Status |
|---|---|---|---|---|---|
| 1 | **Sloth spawns as often as any tier-1 pet.** The shop samples uniformly from every pet up to the unlocked tier, Sloth included | Sloth is a rare spawn (about 1 in 10,000 rolls), not part of the normal tier-1 pool | `sap/pets.py:171` (`pets_up_to_tier`), `sap/pets.py:179` (`random_pet`), `sap/store.py:76` (`_new_shop_pet`), `sap/data/pets.csv:164` | `engine/turtle-fidelity` | Open |
| 2 | **Lime and Pancakes are in the shop's food pool.** They roll at tiers 2 and 6 | Puppy Pack foods, not Turtle Pack | `sap/items.py:50`, `sap/items.py:67` (both default to `packs=("Turtle Pack",)`, `sap/items.py:30`); perks at `sap/perks.py:34`, `sap/perks.py:41` | `engine/turtle-fidelity` | Open |
| 3 | **Bread is missing.** Tier 4 has only Canned Food and Pear | Turtle Pack tier-4 food | `sap/items.py:55`–`57` | `engine/turtle-fidelity` | Open |
| 4 | **`pets.csv` and the abilities predate current pet values.** Measured by the parity tests: 16 pets have old base stats and 10 pets have old ability numbers or limits (e.g. Peacock +4L attack, wiki +3L; Rabbit 4 uses per turn, wiki 3). Full list in [Parity tests](#parity-tests-the-xfail-list) | current wiki values (`sap/data/reference/turtle_2026-12.csv`) | `sap/data/pets.csv` (e.g. Peacock `:179`–`181`, Rabbit `:365`–`367`), `sap/abilities.py` | `engine/turtle-fidelity` | Open |
| 5 | **No life is regained at turn 3.** Lives only go down | at the start of turn 3 a player below the starting lives gains one back | `sap/game.py:43` (`_begin_round`), `sap/game.py:142` (`record_result`); `STARTING_LIVES` at `sap/config.py:6` | `engine/turtle-fidelity` | Open |
| 6 | **A level-up adds one random pet from the next tier to the shop** | a level-up offers a choice of two next-tier pets | `sap/store.py:103` (`add_level_up_pet`) | `engine/level-up-choice` (optional; changes the action space) | Open |
| 7 | **Level-3 ability values are assumed to be 3× level 1.** The scraped text repeats level 2's text for level 3, so every ability scales linearly | per-pet level-3 values from the wiki | `sap/abilities.py:7`–`8`; level-3 rows in `sap/data/pets.csv` (e.g. `:181`, `:367`) | checked in `engine/parity-reference`: every pet's wiki level-3 value follows the same scaling as levels 1–2 (Fish has no level-3 ability, and the engine has none either). The only level-dependent gaps are per pet, in row 4. The level-3 *text* in `pets.csv` is still a copy of level 2 (display only) | Fixed (`engine/parity-reference`, no engine change needed) |
| 8 | **Giraffe and Penguin act at end of turn** | both act at the start of turn (Giraffe since 0.35, Penguin since 0.40) | `sap/abilities.py:224` (Giraffe), `sap/abilities.py:292` (Penguin) | `engine/turtle-fidelity` | Open |
| 9 | **Garlic lets a hit go down to 1 damage** | "Damage can't be reduced to less than 2" | `sap/perks.py:35` (`min_damage=1`) | `engine/turtle-fidelity` | Open (no parity test: the food tests check the pool only) |

Small wording differences that don't change play are not rows: the wiki says Horse's buff, Parrot's
copy and Cupcake last "until next turn", the engine "until end of battle" (both end before the next
shop); Gorilla "works L times per turn", the engine counts per battle (use counters reset at both,
`sap/game.py:50`, `sap/battle.py:48`). The reference's `notes` column lists the wiki's own
ambiguities (e.g. Hippo's infobox says 4/7 while its History says 4/6; Dodo's says 4/2 vs 3/2).

## Parity tests: the xfail list

The pinned reference is `sap/data/reference/turtle_2026-12.csv` (60 pets × 3 levels) and
`sap/data/reference/turtle_2026-12_food.csv` (18 foods), read from the wiki on 2026-12-09 (format:
[sap/data/reference/README.md](../sap/data/reference/README.md)). The tests in `tests/parity/`
check the engine against it:

| Test | What it checks |
|---|---|
| `test_pet_parity.py::test_pool_matches_reference` | the engine's pet pool is the wiki's 60 pets |
| `test_pet_parity.py::test_base_stats[pet]` | tier, attack, health in `PET_POOL` (`sap/data/pets.csv`) |
| `test_pet_parity.py::test_trigger[pet]` | the ability's trigger |
| `test_pet_parity.py::test_ability_numbers[pet-L1..L3]` | the ability's numbers and use limit at each level, measured by running it: one small `sap.events.Context` scenario per pet in `tests/parity/probes.py` |
| `test_food_parity.py::test_food_pool[tierN]` | the foods that roll at each tier |

Every known mismatch is a strict xfail: when a fix makes it pass, pytest reports `XPASS(strict)` as
a failure, so the fix must also delete the marker (in `BASE_STAT_MISMATCHES`,
`TRIGGER_MISMATCHES`, `ABILITY_MISMATCHES` in `tests/parity/test_pet_parity.py:16`, `:36`, `:88`–`:99`
or `FOOD_POOL_MISMATCHES` in `tests/parity/test_food_parity.py:9`) and close the row above.
51 xfails today. List them with `uv run python -m pytest tests/parity -q -rx`.

| Test id | Engine | Wiki | Row |
|---|---|---|---|
| `test_pool_matches_reference` | 61 pets (Sloth included) | 60 pets | 1 |
| `test_food_pool[tier2]` | Cupcake, Meat Bone, Sleeping Pill, **Lime** | Cupcake, Meat Bone, Sleeping Pill | 2 |
| `test_food_pool[tier4]` | Canned Food, Pear | Canned Food, Pear, **Bread** | 3 |
| `test_food_pool[tier6]` | Melon, Mushroom, Pizza, Steak, **Pancakes** | Melon, Mushroom, Pizza, Steak | 2 |
| `test_base_stats[Duck]` | 2/3 | 2/2 | 4 |
| `test_base_stats[Otter]` | 1/3 | 1/4 | 4 |
| `test_base_stats[Pigeon]` | 3/1 | 3/2 | 4 |
| `test_base_stats[Kangaroo]` | 2/3 | 2/2 | 4 |
| `test_base_stats[Snail]` | 2/2 | 2/3 | 4 |
| `test_base_stats[Worm]` | 1/3 | 1/4 | 4 |
| `test_base_stats[Camel]` | 3/4 | 3/3 | 4 |
| `test_base_stats[Hippo]` | 4/5 | 4/7 (infobox; History says 4/6) | 4 |
| `test_base_stats[Penguin]` | 1/3 | 2/3 | 4 |
| `test_base_stats[Armadillo]` | 2/6 | 4/8 | 4 |
| `test_base_stats[Rhino]` | 6/9 | 6/7 | 4 |
| `test_base_stats[Scorpion]` | 1/1 | 1/3 | 4 |
| `test_base_stats[Dragon]` | 6/8 | 3/8 | 4 |
| `test_base_stats[Fly]` | 5/5 | 4/4 | 4 |
| `test_base_stats[Snake]` | 6/6 | 8/3 | 4 |
| `test_base_stats[Wolverine]` | 5/4 | 5/7 | 4 |
| `test_trigger[Giraffe]` | End turn | Start of turn | 8 |
| `test_trigger[Penguin]` | End turn | Start of turn | 8 |
| `test_ability_numbers[Bison-L1..L3]` | +L / +2L | +2L / +2L | 4 |
| `test_ability_numbers[Crab-L1..L3]` | sets health to 50L% of the healthiest friend | gains 25L% of it | 4 |
| `test_ability_numbers[Dragon-L1..L3]` | no use limit | 4 times per turn | 4 |
| `test_ability_numbers[Hippo-L1..L3]` | no use limit | 3 times per battle | 4 |
| `test_ability_numbers[Ox-L2]`, `[Ox-L3]` | +L attack | +1 attack at every level | 4 |
| `test_ability_numbers[Peacock-L1..L3]` | +4L attack | +3L attack | 4 |
| `test_ability_numbers[Rabbit-L1..L3]` | 4 times per turn | 3 times per turn | 4 |
| `test_ability_numbers[Snail-L1..L3]` | all friends +L health | three nearest friends ahead +L attack | 4 |
| `test_ability_numbers[Snake-L1..L3]` | no use limit | 5 times per turn | 4 |
| `test_ability_numbers[Wolverine-L1..L3]` | removes 2L health | removes 3L health | 4 |

## How this page is maintained

- `tests/parity/` checks the engine against the pinned reference (above). A new wiki snapshot is a
  new file in `sap/data/reference/`, never an edit of the old one.
- A fix closes a row (status **Fixed**, with the branch) and removes its xfail marker.
- Any rule change makes old checkpoints and ghost pools measure a different game. Record it here
  and in [game-rules.md](game-rules.md).
- Any change to `sap/data/pets.csv`, items (`sap/items.py`), perks (`sap/perks.py`), ability
  behaviour or `sap/config.py` needs an `ENGINE_VERSION` bump in `sap/version.py`. Training then
  refuses older checkpoints and ghost pools unless `--allow-engine-mismatch` is passed
  ([architecture.md](architecture.md#engine-version)).

See [roadmap.md](roadmap.md) for the order of these branches.

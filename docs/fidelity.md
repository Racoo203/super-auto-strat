# Fidelity to the real game

**Target:** Turtle Pack, as described on [superautopets.wiki.gg](https://superautopets.wiki.gg)
as of 2026-12-09. The engine's pack is set in `sap/config.py:4` (`PACK = "Turtle Pack"`).

The engine is close to the real game but not identical. Each known difference is listed below.
Policies, ghost pools and checkpoints trained on this engine have learned **this** rule set.
Results do not transfer to the real game until these rows are closed.

Status values: **Open** (the engine still differs), **Fixed** (fixed, with the PR named), **Won't fix**
(kept on purpose, with a reason).

| # | Deviation | Real game | Where in the code | Fix | Status |
|---|---|---|---|---|---|
| 1 | **Sloth spawned as often as any tier-1 pet** | Sloth is a rare spawn (about 1 in 10,000 rolls), not part of the normal tier-1 pool | `sap/pets.py:50` (`RARE_PETS`, left out of `pets_up_to_tier` `:175` and `pets_of_tier`), `sap/store.py:71` (one draw per roll against `SLOTH_CHANCE`, `sap/config.py:18`: the leftmost unfrozen slot becomes a Sloth) | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 2 | **Lime and Pancakes were in the shop's food pool** | Puppy Pack foods, not Turtle Pack | `sap/items.py:68`–`69`: still defined, with `packs=("Puppy Pack",)`, so they never roll | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 3 | **Bread was missing** | Turtle Pack tier-4 food: held perk, "End turn → gain +7 health until next turn" (added in 0.46) | `sap/items.py:57`, perk `sap/perks.py:38`, handler `sap/abilities.py:518` (a temporary +7 health, cleared after the battle; the perk stays) | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 4 | **`pets.csv` and the abilities predated current pet values**: 16 pets had old base stats and 10 pets old ability numbers or limits (e.g. Peacock +4L attack, wiki +3L; Rabbit 4 uses per turn, wiki 3) | current wiki values (`sap/data/reference/turtle_2026-12.csv`) | `sap/data/pets.csv` (stats and display text), `sap/abilities.py` (Bison, Crab, Dragon, Hippo, Ox, Peacock, Rabbit, Snail, Snake, Wolverine) | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 5 | **No life was regained at turn 3** | at the start of turn 3 a player below the starting lives gains one back | `sap/game.py:45` (`_begin_round`), `LIFE_REGAIN_ROUND` at `sap/config.py:7` | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 6 | **A level-up added one random pet from the next tier to the shop** | a level-up puts two random pets one tier higher "linked at the left side of the shop"; only one can be bought ([Experience](https://superautopets.wiki.gg/wiki/Experience)) | `sap/store.py:107` (`add_level_up_pair`: two distinct next-tier pets, max tier 6, inserted at the left; sold slots make room, no reward if the shop has no room for both), `:125` (`_drop_partner`: buying one removes the other), `:182` (freezing one freezes both), `:67` (a reroll keeps only frozen pairs); called from `sap/events.py:277` | `engine/level-up-choice` | Fixed (`engine/level-up-choice`) |
| 7 | **Level-3 ability values were assumed to be 3× level 1** | per-pet level-3 values from the wiki | `sap/abilities.py`; checked per level by `tests/parity/` | checked in `engine/parity-reference`: every level-3 value follows the same scaling as levels 1–2 (Fish has no level-3 ability, and the engine has none either). The level-3 *text* in `pets.csv` is still a copy of level 2 for pets not changed in row 4 (display only) | Fixed (`engine/parity-reference`, no engine change needed) |
| 8 | **Giraffe and Penguin acted at end of turn** | both act at the start of turn (Giraffe since 0.35, Penguin since 0.40) | `sap/abilities.py:225` (Giraffe), `sap/abilities.py:294` (Penguin) | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`) |
| 9 | **Garlic let a hit go down to 1 damage** | "Damage can't be reduced to less than 2" | `sap/perks.py:36` (`min_damage=2`); `sap/events.py:224` keeps a hit already below 2 as it is | `engine/turtle-fidelity` | Fixed (`engine/turtle-fidelity`; no parity test: the food tests check the pool only, `tests/engine/test_abilities.py` checks it) |
| 10 | **Combining two level-2 pets earned the level-up reward** | "This reward will not be given if two level 2 pets are combined" ([Experience](https://superautopets.wiki.gg/wiki/Experience)) | `sap/store.py:160` (`_earns_reward`), passed to `Context.level_up(..., reward)` at `sap/events.py:277` | `engine/level-up-choice` | Fixed (`engine/level-up-choice`) |

Small wording differences that don't change play are not rows: the wiki says Horse's buff, Parrot's
copy, Cupcake and Bread last "until next turn", the engine "until end of battle" (both end before
the next shop); Gorilla "works L times per turn", the engine counts per battle (use counters reset
at both, `sap/game.py:52`, `sap/battle.py:48`). The reference's `notes` column lists the wiki's own
ambiguities (e.g. Hippo's infobox says 4/7 while its History says 4/6: the engine uses 4/7; Dodo's
says 4/2 vs 3/2).

Rows 6 and 10 (`engine/level-up-choice`) keep the 132 actions: reward pets are bought with the
normal buy actions. The observation gains a *linked* flag in every pet block (1164 → 1176 numbers),
so checkpoints and ghost pools from `ENGINE_VERSION` 2 are incompatible. The branch brief first
proposed a blocking offer resolved by two new `pick_levelup` actions; the wiki's model was chosen
instead. The wiki does not say what a reroll does to the pair: the engine treats reward pets like
other shop pets (rerolled away unless frozen).

## Parity tests

The pinned reference is `sap/data/reference/turtle_2026-12.csv` (60 pets × 3 levels) and
`sap/data/reference/turtle_2026-12_food.csv` (18 foods), read from the wiki on 2026-12-09 (format:
[sap/data/reference/README.md](../sap/data/reference/README.md)). The tests in `tests/parity/`
check the engine against it:

| Test | What it checks |
|---|---|
| `test_pet_parity.py::test_pool_matches_reference` | the shop pool is the wiki's 60 pets; Sloth is the only other pet the engine knows |
| `test_pet_parity.py::test_base_stats[pet]` | tier, attack, health in `PET_POOL` (`sap/data/pets.csv`) |
| `test_pet_parity.py::test_trigger[pet]` | the ability's trigger |
| `test_pet_parity.py::test_ability_numbers[pet-L1..L3]` | the ability's numbers and use limit at each level, measured by running it: one small `sap.events.Context` scenario per pet in `tests/parity/probes.py` |
| `test_food_parity.py::test_food_pool[tierN]` | the foods that roll at each tier |

**No xfails today** (51 before `engine/turtle-fidelity`). A new known mismatch is added as a strict
xfail: put it in `BASE_STAT_MISMATCHES`, `TRIGGER_MISMATCHES` or `ABILITY_MISMATCHES`
(`tests/parity/test_pet_parity.py:16`, `:19`, `:68`) or `FOOD_POOL_MISMATCHES`
(`tests/parity/test_food_parity.py:9`), with a row above. When a fix makes it pass, pytest reports
`XPASS(strict)` as a failure, so the fix must also delete the marker and close the row. List them
with `uv run python -m pytest tests/parity -q -rx`.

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

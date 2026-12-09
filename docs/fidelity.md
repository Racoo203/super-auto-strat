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
| 4 | **`pets.csv` predates current pet values.** Examples: Peacock gains +4 / +8 attack at L1 / L2 (wiki: +3 per level); Rabbit works 4 times per turn (wiki: 3) | current wiki values | `sap/data/pets.csv:179`–`181` (Peacock), `sap/data/pets.csv:365`–`367` (Rabbit); the full list comes from the parity reference | `engine/parity-reference` (find them), `engine/turtle-fidelity` (fix them) | Open |
| 5 | **No life is regained at turn 3.** Lives only go down | at the start of turn 3 a player below the starting lives gains one back | `sap/game.py:43` (`_begin_round`), `sap/game.py:142` (`record_result`); `STARTING_LIVES` at `sap/config.py:6` | `engine/turtle-fidelity` | Open |
| 6 | **A level-up adds one random pet from the next tier to the shop** | a level-up offers a choice of two next-tier pets | `sap/store.py:103` (`add_level_up_pet`) | `engine/level-up-choice` (optional; changes the action space) | Open |
| 7 | **Level-3 ability values are assumed to be 3× level 1.** The scraped text repeats level 2's text for level 3, so every ability scales linearly | per-pet level-3 values from the wiki | `sap/abilities.py:7`–`8`; level-3 rows in `sap/data/pets.csv` (e.g. `:181`, `:367`) | `engine/parity-reference` (check), `engine/turtle-fidelity` (fix) | Open |

## How this page is maintained

- The `engine/parity-reference` branch adds a pinned reference table built from the wiki and parity
  tests. Every known mismatch becomes a `pytest.mark.xfail(strict=True)` test, listed here.
- A fix closes a row (status **Fixed**, with the branch) and removes its xfail marker.
- Any rule change makes old checkpoints and ghost pools measure a different game. Record it here
  and in [game-rules.md](game-rules.md).
- Any change to `sap/data/pets.csv`, items (`sap/items.py`), perks (`sap/perks.py`), ability
  behaviour or `sap/config.py` needs an `ENGINE_VERSION` bump in `sap/version.py`. Training then
  refuses older checkpoints and ghost pools unless `--allow-engine-mismatch` is passed
  ([architecture.md](architecture.md#engine-version)).

See [roadmap.md](roadmap.md) for the order of these branches.

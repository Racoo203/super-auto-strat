## 4. Turtle Pack fidelity fixes — `engine/turtle-fidelity`

Depends on: 3.

```text
Fix the engine deviations listed in docs/fidelity.md and turn the xfail parity tests in tests/parity/ into passing tests. Bump ENGINE_VERSION in sap/version.py.
1. Sloth: remove it from uniform shop sampling (sap/pets.py random_pet, pets_up_to_tier). Add a 1/10,000 chance per roll that the leftmost unfrozen pet slot is a Sloth (sap/store.py _roll). Replace Sloth as a filler pet in tests (tests/test_shop_features.py) with a real tier-1 pet or a test helper.
2. Foods (sap/items.py): remove Lime and Pancakes from the Turtle Pack (keep them defined with packs=('Puppy Pack',) if other code needs them). Add Bread (tier 4). Check its perk, value and cost on https://superautopets.wiki.gg/wiki/Bread and implement it in sap/perks.py and sap/abilities.py.
3. Lives (sap/game.py): at the start of round 3, if lives < STARTING_LIVES, gain one life.
4. Fix every pet whose numbers differ from the reference (at least Peacock +3 attack per level, Rabbit 3 uses per turn), in sap/abilities.py and sap/data/pets.csv.
The observation and action sizes may change (sap/env/observation.py), so old checkpoints won't load; that is expected. Update docs/game-rules.md and docs/fidelity.md. Run the full suite and the smoke train.
```

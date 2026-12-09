## 3. Parity reference and tests — `engine/parity-reference`

Depends on: 2.

```text
Create a pinned reference for Turtle Pack pets and a parity test suite in this repo (Super Auto Pets-style engine in sap/).
1. Build sap/data/reference/turtle_<YYYY-MM>.csv with columns pet, tier, attack, health, level, trigger, numbers (the ability's numeric values per level, e.g. attack_gain=3;health_gain=0), uses_limit, limit_scope (turn/battle), source_url. Fill it from https://superautopets.wiki.gg pages for all 60 Turtle Pack pets plus the Turtle Pack food list (Turtle_Pack page: T1 Honey, Apple; T2 Cupcake, Meat Bone, Sleeping Pill; T3 Cake, Salad Bowl, Garlic; T4 Pear, Canned Food, Bread; T5 Sushi, Chocolate, Chili; T6 Pizza, Mushroom, Melon, Steak). Record anything ambiguous in a notes column.
2. tests/parity/test_pet_parity.py: parametrised over the reference, construct small scenarios with sap.events.Context and check each ability's numbers at levels 1-3 and base stats against sap/data/pets.csv. Mark known mismatches with pytest.mark.xfail(strict=True, reason=...), not skip, so fixing one forces removing its marker.
3. tests/parity/test_food_parity.py: the shop food pool per tier equals the reference.
Don't change engine behaviour in this branch. Update docs/fidelity.md with the list of xfails.
```

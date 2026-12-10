# Pinned reference: the real game's Turtle Pack

These files record the real game's values, as written on
[superautopets.wiki.gg](https://superautopets.wiki.gg), so the engine can be checked against them
(`tests/parity/`). The engine does **not** read them: they are not part of the engine fingerprint
(`sap/version.py`) and editing them changes no rule.

| File | Content |
|---|---|
| `turtle_2026-12.csv` | the 60 Turtle Pack pets, one row per (pet, level): 180 rows. Read 2026-12-09 |
| `turtle_2026-12_food.csv` | the 18 Turtle Pack foods (the Turtle_Pack page's food list). Read 2026-12-09 |

Sloth is not in the wiki's Turtle Pack list, so it has no row (see `docs/fidelity.md`, row 1).

## Pet columns

| Column | Meaning |
|---|---|
| `pet`, `tier`, `attack`, `health` | name, shop tier and base stats from the page's infobox (the same at every level) |
| `level` | 1, 2 or 3 |
| `trigger` | the ability's trigger as the wiki writes it (`Level-up`, `Tier 1 friend bought`...); `Passive` for Cat and Tiger |
| `numbers` | the ability's numbers at this level, `key=value;key=value` (keys below); empty if it has none |
| `uses_limit`, `limit_scope` | "Works N times per turn / battle": N and `turn` or `battle`; empty if unlimited |
| `source_url` | the wiki page |
| `notes` | anything ambiguous on the page (infobox vs History, wording) |

`numbers` keys:

| Key | Meaning |
|---|---|
| `attack_gain`, `health_gain` | stats given to each target (or gained) |
| `targets` | how many pets it affects |
| `damage` | damage dealt per hit |
| `repeats` | "Triggers N times" |
| `percent` | a percentage (of attack, of health...) |
| `gold` | gold gained |
| `discount` | gold taken off each shop food |
| `stock_count`, `price`, `food_level` | foods stocked, their price, and which one (1 = Apple/Milk, 2 = Better, 3 = Best) |
| `summon_count`, `summon_attack`, `summon_health`, `summon_level` | pets summoned and their stats / level |
| `copy_level` | the level an ability is copied or repeated at (Parrot, Tiger) |
| `multiplier` | food stat multiplier (Cat) |
| `health_loss` | health removed (not damage: Wolverine) |

## Food columns

`food, tier, cost, effect, numbers, source_url, notes`. The wiki gives no cost in the infobox; 3 gold
is assumed unless the page says otherwise (Sleeping Pill: 1). `numbers` uses the keys above plus
`damage_reduction`, `min_damage` and `xp`.

## Updating

Never edit a pinned file in place. To follow a game update, add a new file for the new month
(`turtle_<YYYY-MM>.csv`), point `tests/parity/reference.py` at it, and record the changes in
`docs/fidelity.md`.

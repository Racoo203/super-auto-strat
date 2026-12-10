# Game rules

[← Documentation home](../README.md#documentation)

Super Auto Strat is a simplified, text-based auto-battler inspired by Super Auto Pets. You build a
team of pets in a shop, then it fights another team on its own. This page is the reference for the
rules as the code implements them. Every number here is a constant in
[`sap/config.py`](../sap/config.py), so change it there, not here.

To play: `python main.py`. To drive the game from code: [engine.md](engine.md).

## The shape of a game

```
START ──► STORE ──► FIGHT ──► game over? ──no──► STORE ...
                                  │
                                 yes ──► victory (10 wins) or defeat (0 lives)
```

1. **Start.** You name your team. You have **5 lives**, 0 wins and 0 losses.
2. **Store.** You get **10 credits** and a fresh shop, and act until you choose to fight.
   Leftover credits are **not** carried over.
3. **Fight.** Your team battles an opponent of the same size.
   - Win: +1 win.
   - Loss: +1 loss and −1 life.
   - Draw (both teams wiped at the same time): nothing changes.
4. The game ends at **10 wins** (victory) or **0 lives** (defeat). Otherwise, back to the store.
5. **Life back at round 3.** At the start of round 3, a player below 5 lives gains one back
   (once per game, never above 5; `LIFE_REGAIN_ROUND` in `sap/config.py`).

Battles run on **copies** of the teams, so every pet starts the next round at full stats.
Fighting with an empty team is an automatic loss.

## The store

| Thing | Value |
|---|---|
| Credits per round | 10 |
| Pet cost | 3 |
| Food cost | 3 (Sleeping Pill 1; food stocked by abilities can be cheaper or free) |
| Reroll | 1 |
| Sell | 1 credit per level (1/2/3), + a Cake bonus |
| Team size | 5 pets; position 0 is the front and fights first |
| Shop pet slots | 3, then 4 from round 5, then 5 from round 9 (abilities can add more, up to 7) |
| Shop food slots | 1, then 2 from round 3 (up to 6) |

### What you can do in the store

| Action | Rule |
|---|---|
| **Buy a pet** | needs 3 credits and a free team slot. The shop slot stays empty until the next reroll or round |
| **Stack** | buy a pet onto the same pet on your team (works even with a full team), or **combine** two of the same pet already on the team for free. Can't be undone |
| **Buy food** | needs the credits; food aimed at one pet needs a pet on the team. Food is either eaten for an effect or held as a perk |
| **Sell** | fires the pet's Sell ability, removes it (and its perk) and gives you credits |
| **Reroll** | 1 credit; refills every shop slot that isn't frozen |
| **Freeze / unfreeze** | free. A frozen slot survives rerolls and the next round (moved to the front). Buying it clears the freeze |
| **Move / swap** | reorder your team, free |
| **End turn** | go fight. Allowed at any time |

### Tiers

Pets and food come in tiers 1–6. A new tier unlocks every 2 rounds: rounds 1–2 → tier 1,
rounds 3–4 → tier 2, … round 11 and later → tier 6. The shop and random opponents only roll
unlocked tiers.

The content is the **Turtle Pack** (`config.PACK`): 60 pets in the shop pool, all with their
abilities implemented, plus the **Sloth** (1/1, no ability), which is not in the pool: each shop
roll has a 1 in 10,000 chance (`SLOTH_CHANCE`) to put a Sloth in the leftmost unfrozen pet slot.
Pet stats come from `sap/data/pets.csv` and match the wiki
([fidelity.md](fidelity.md)). Attack and health are capped at 50.

## Levelling

- Every stacked copy adds 1 xp (a stacked pet also brings its own xp).
  **3 copies → level 2, 6 copies → level 3** (the maximum).
- A stacked pet keeps the **higher attack and the higher health** of the two, **+1/+1**, and keeps
  a perk if either had one.
- **Level-up reward.** When a pet levels up in the shop (by stacking or eating Chocolate), two
  different pets from the tier *above* the unlocked one (max tier 6) appear **linked** at the left
  of the shop (`~LINKED~`). They cost the normal price; buying one removes the other. Freezing one
  freezes both; a reroll removes an unfrozen pair. Sold slots make room for the pair; if the shop
  (7 pet slots) still has no room for both, the reward is lost. **Combining two level-2 pets**
  into a level-3 pet earns no reward.

## The fight

- Only the front pet (position 0) of each team fights.
- **Both front pets strike at the same moment**: each deals its attack to the other, then both take
  the damage, then fainted pets are removed and the next pet moves up.
- This repeats until one or both teams are empty.
- Damage equals attack. There is no randomness in the strikes themselves. Abilities that pick
  "random" targets use the game's seeded random generator.

## Abilities

Every pet ability is a **trigger** and an **effect**: "Faint → give one random friend +1/+1".

- **Triggers:** start of battle, before/after attack, friend ahead attacks, hurt, friend hurt,
  faint, friend faints, friend ahead faints, knock out, summoned, friend summoned, buy, friend
  bought, sell, level up, eats food, friendly ate food, start of turn, end of turn. Cat and Tiger
  are passive rules instead.
- **Order:** when several pets react to the same event, the highest attack acts first (ties are
  broken by the seeded random generator). Effects can set off more events, and they all resolve in
  order.
- **Level scaling:** most effects scale linearly with level (level 3 is three times level 1).
  The exceptions follow the wiki: Ox always gains +1 attack, Rabbit's, Dragon's, Hippo's and
  Snake's use limits don't grow with level.
- **Shop vs battle:** changes made in the shop are permanent. Changes made in battle only touch the
  battle copies. "Until end of battle" buffs bought in the shop (Cupcake, Horse, Dog) wear off
  after the fight.
- Buying a pet also counts as **summoning** it, so Horse, Dog, Turkey and Scorpion react to it.
- "N times per turn / per battle" limits reset at the start of each turn and each battle.

How abilities are implemented: [architecture.md](architecture.md#how-an-ability-fires).

## Food and perks

Food is either **eaten** for an instant effect or gives the pet a **perk** it holds. A pet holds
at most one perk; a new one replaces the old.

| Tier | Eaten (instant) | Perk (held) |
|---|---|---|
| 1 | Apple: +1/+1 | Honey: faint → summon a 1/1 Bee |
| 2 | Cupcake: +3/+3 until end of battle. Sleeping Pill (1 credit): the pet faints | Meat Bone: +3 attack damage |
| 3 | Salad Bowl: 2 random pets +1/+1 | Garlic: −2 damage taken, never below 2 (a 1-damage hit stays 1). Cake: end of turn → +1 sell value |
| 4 | Canned Food: shop pets +1/+1, now and later. Pear: +2/+2 | Bread: end of turn → +7 health until end of battle (the perk stays) |
| 5 | Chocolate: +1 xp. Sushi: 3 random pets +1/+1 | Chili: also hits the 2nd enemy for 5 |
| 6 | Pizza: 2 random pets +2/+2 | Melon: −20 damage once. Mushroom: come back as 1/1. Steak: +20 attack damage once |
| only stocked by abilities | Bread Crumbs +1/+0 (Pigeon). Milk +1/+2, Better Milk +2/+4, Best Milk +3/+6 (Cow). Apple, Better Apple +2/+2, Best Apple +3/+3 (Worm)\* | Coconut: ignore one hit (Gorilla). Peanut: knock out whatever it attacks and hurts (Scorpion) |

\* Better and Best Apple values are assumed by analogy with Milk.

- A Cat multiplies the stats of food eaten (×2 / ×3 / ×4 by level), twice per turn.
- Damage perks (Meat Bone, Garlic, Melon, Steak) apply to all damage, from attacks and from
  abilities. Peanut and Chili only apply to attacks.
- Lime and Pancakes are Puppy Pack foods: defined in `sap/items.py` but never rolled.

## Opponents

Each round you fight either:

- a **random team** of unlocked-tier pets, the same size as yours (minimum 1), or
- a **ghost**: a saved copy of a team another player (usually another copy of the agent) built at
  the same round. See [architecture.md](architecture.md#self-play-with-ghosts).

The terminal game uses random teams.

## Known quirks

- In the scraped pet data, the level-3 ability text repeats level 2's for pets whose ability
  didn't change in `engine/turtle-fidelity`. That text is only for display; the code is the source
  of truth, checked against the wiki by `tests/parity/`.
- Values are taken from the Super Auto Pets wiki, simplified: one front pet fights at a time, and
  a fixed 10 credits per round.

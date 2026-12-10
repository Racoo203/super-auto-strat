"""One probe per Turtle Pack pet: measure what the engine's ability does at a given level.

`PROBES[name](level)` builds a minimal scenario with sap.events.Context (a shop context or a battle
context), fires the pet's trigger the way the engine does, resolves the event queue, and returns
the measured numbers with the same keys as the reference's `numbers` column
(sap/data/reference/README.md), plus `uses` for abilities the wiki limits ("Works N times per
turn/battle"): the probe fires the trigger more often than any limit and counts the times it worked.

Probes only observe the engine; they never patch its behaviour. Where the engine fires an ability on
a different trigger than the wiki (Giraffe, Penguin), the probe uses the engine's trigger so the
numbers are still compared; the trigger itself is checked in test_pet_parity.test_trigger.
"""

from typing import Callable

from sap.events import Context, Event, Trigger
from sap.items import ITEM_POOL, feed
from sap.perks import PERKS
from sap.pets import Pet, make_pet, xp_for
from tests.parity.reference import P, battle_ctx, dummy, shop_ctx

Probe = Callable[[int], dict]
PROBES: dict[str, Probe] = {}

TRIALS = 8  # more than any "works N times" limit in the reference (Snake: 5)
APPLES = ("Apple", "Better Apple", "Best Apple")
MILKS = ("Milk", "Better Milk", "Best Milk")


def probe(name: str):
    def register(fn: Probe) -> Probe:
        PROBES[name] = fn
        return fn

    return register


# --- helpers ---------------------------------------------------------------------------------------
def snap(pets: list[Pet]) -> list[tuple[int, int]]:
    return [(p.attack, p.health) for p in pets]


def changes(pets: list[Pet], before: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(attack gained, health gained) for each pet whose stats changed."""
    return [(p.attack - a, p.health - h) for p, (a, h) in zip(pets, before) if (p.attack, p.health) != (a, h)]


def gains(ch: list[tuple[int, int]], targets: bool = True, attack: bool = True, health: bool = True) -> dict:
    """Turn a changes() list into reference keys. Every target must get the same buff."""
    assert len(set(ch)) <= 1, f"targets got different buffs: {ch}"
    da, dh = ch[0] if ch else (0, 0)
    out = {}
    if attack:
        out["attack_gain"] = da
    if health:
        out["health_gain"] = dh
    if targets:
        out["targets"] = len(ch)
    return out


def kill(ctx: Context, pet: Pet) -> None:
    pet.take_damage(pet.health)
    ctx.resolve()


def fire(ctx: Context, *events: Event) -> None:
    for event in events:
        ctx.emit(event)
    ctx.resolve()


def record_damage(ctx: Context) -> list[tuple[Pet | None, Pet, int]]:
    """Record every ctx.damage call as (source, target, amount), without changing what it does."""
    calls = []
    original = ctx.damage

    def damage(target, amount, source=None, attack=False):
        calls.append((source, target, amount))
        return original(target, amount, source=source, attack=attack)

    ctx.damage = damage
    return calls


def summoned(team, names_before: list[Pet]) -> list[Pet]:
    return [p for p in team if not any(p is q for q in names_before)]


def summon_numbers(new: list[Pet], level: bool = False) -> dict:
    out = {"summon_count": len(new)}
    if new:
        out |= {"summon_attack": new[0].attack, "summon_health": new[0].health}
        if level:
            out["summon_level"] = new[0].level
    return out


def leveled(level: int, a: int = 1, h: int = 20) -> Pet:
    pet = dummy(a, h)
    pet.xp = xp_for(level)
    return pet


def stocked(store, before: int) -> list:
    return [s for s in store.item_slots[before:] if s]


# --- tier 1 ----------------------------------------------------------------------------------------
@probe("Ant")
def ant(lv):
    pet, friends = P("Ant", 2, 2, lv), [dummy() for _ in range(4)]
    ctx, team, _ = battle_ctx([pet, *friends], [dummy()])
    before = snap(friends)
    kill(ctx, pet)
    return gains(changes(friends, before))


@probe("Beaver")
def beaver(lv):
    pet, friends = P("Beaver", 3, 2, lv), [dummy() for _ in range(4)]
    ctx, team, _ = shop_ctx([pet, *friends])
    before = snap(friends)
    fire(ctx, Event(Trigger.SELL, pet, team, 0))
    return gains(changes(friends, before), health=False)


@probe("Cricket")
def cricket(lv):
    pet = P("Cricket", 1, 3, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    kill(ctx, pet)
    return summon_numbers(summoned(team, []))


@probe("Duck")
def duck(lv):
    pet = P("Duck", 2, 3, lv)
    ctx, team, store = shop_ctx([pet])
    shop = [p for p in store.pet_slots if p]
    before = snap(shop)
    fire(ctx, Event(Trigger.SELL, pet, team, 0))
    return gains(changes(shop, before), targets=False, attack=False)


@probe("Fish")
def fish(lv):
    if lv == 3:  # a level-3 Fish cannot level up again: no ability
        return {}
    pet, friends = P("Fish", 2, 3, lv), [dummy() for _ in range(4)]
    ctx, team, _ = shop_ctx([pet, *friends])
    before = snap(friends)
    pet.xp = xp_for(lv + 1)  # the L-row of the wiki fires when the Fish leaves level L
    ctx.level_up(pet, team)
    ctx.resolve()
    return gains(changes(friends, before))


@probe("Horse")
def horse(lv):
    pet, new = P("Horse", 2, 1, lv), dummy()
    ctx, team, _ = shop_ctx([pet])
    before = snap([new])
    team.add(new)
    fire(ctx, Event(Trigger.FRIEND_SUMMONED, new, team))
    return gains(changes([new], before), targets=False, health=False)


@probe("Mosquito")
def mosquito(lv):
    pet = P("Mosquito", 2, 2, lv)
    ctx, _, _ = battle_ctx([pet], [dummy() for _ in range(5)])
    hits = record_damage(ctx)
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    hits = [h for h in hits if h[0] is pet]
    return {"damage": hits[0][2], "targets": len({id(t) for _, t, _ in hits})}


@probe("Otter")
def otter(lv):
    pet, friends = P("Otter", 1, 3, lv), [dummy() for _ in range(4)]
    ctx, team, _ = shop_ctx([pet, *friends])
    before = snap(friends)
    fire(ctx, Event(Trigger.BUY, pet, team))
    return gains(changes(friends, before), attack=False)


@probe("Pig")
def pig(lv):
    pet = P("Pig", 4, 1, lv)
    ctx, team, store = shop_ctx([pet])
    before = store.credits
    fire(ctx, Event(Trigger.SELL, pet, team, 0))
    return {"gold": store.credits - before}


@probe("Pigeon")
def pigeon(lv):
    pet = P("Pigeon", 3, 1, lv)
    ctx, team, store = shop_ctx([pet])
    before = len(store.item_slots)
    fire(ctx, Event(Trigger.SELL, pet, team, 0))
    new = stocked(store, before)
    return {"stock_count": len(new), "price": new[0].price}


# --- tier 2 ----------------------------------------------------------------------------------------
@probe("Crab")
def crab(lv):
    pet, friend = P("Crab", 4, 1, lv), dummy(1, 40)
    ctx, _, _ = battle_ctx([pet, friend], [dummy()])
    before = pet.health
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    return {"percent": 100 * (pet.health - before) // friend.health}


@probe("Flamingo")
def flamingo(lv):
    pet, friends = P("Flamingo", 3, 2, lv), [dummy() for _ in range(4)]
    ctx, _, _ = battle_ctx([pet, *friends], [dummy()])
    before = snap(friends)
    kill(ctx, pet)
    ch = changes(friends, before)
    assert changes(friends[:len(ch)], before[:len(ch)]) == ch, "Flamingo buffs the nearest friends behind"
    return gains(ch)


@probe("Hedgehog")
def hedgehog(lv):
    pet = P("Hedgehog", 4, 2, lv)
    ctx, _, _ = battle_ctx([pet, dummy()], [dummy()])
    hits = record_damage(ctx)
    kill(ctx, pet)
    amounts = {amount for source, _, amount in hits if source is pet}
    assert len(amounts) == 1
    return {"damage": amounts.pop()}


@probe("Kangaroo")
def kangaroo(lv):
    front, pet = dummy(), P("Kangaroo", 2, 3, lv)
    ctx, team, _ = battle_ctx([front, pet], [dummy()])
    before = snap([pet])
    fire(ctx, Event(Trigger.FRIEND_AHEAD_ATTACKS, front, team, 0))
    return gains(changes([pet], before), targets=False)


@probe("Peacock")
def peacock(lv):
    pet = P("Peacock", 2, 40, lv)
    ctx, _, _ = battle_ctx([pet], [dummy()])
    before = pet.attack
    ctx.damage(pet, 1)
    ctx.resolve()
    return {"attack_gain": pet.attack - before}


@probe("Rat")
def rat(lv):
    pet, enemy = P("Rat", 3, 6, lv), dummy()
    ctx, _, theirs = battle_ctx([pet], [enemy])
    kill(ctx, pet)
    return summon_numbers(summoned(theirs, [enemy]))


@probe("Snail")
def snail(lv):
    friends, pet = [dummy() for _ in range(4)], P("Snail", 2, 2, lv)
    ctx, team, store = shop_ctx([*friends, pet])
    store.lost_last_battle = True
    before = snap(friends)
    fire(ctx, Event(Trigger.END_TURN))
    return gains(changes(friends, before))


@probe("Spider")
def spider(lv):
    pet = P("Spider", 2, 2, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    kill(ctx, pet)
    return summon_numbers(summoned(team, []), level=True)


@probe("Swan")
def swan(lv):
    ctx, team, store = shop_ctx([P("Swan", 1, 2, lv)])
    before = store.credits
    fire(ctx, Event(Trigger.START_TURN))
    return {"gold": store.credits - before}


@probe("Worm")
def worm(lv):
    ctx, team, store = shop_ctx([P("Worm", 1, 3, lv)])
    before = len(store.item_slots)
    fire(ctx, Event(Trigger.START_TURN))
    new = stocked(store, before)
    return {"stock_count": len(new), "price": new[0].price, "food_level": APPLES.index(new[0].item.name) + 1}


# --- tier 3 ----------------------------------------------------------------------------------------
@probe("Badger")
def badger(lv):
    pet = P("Badger", 10, 3, lv)
    ctx, _, _ = battle_ctx([dummy(), pet, dummy()], [dummy()])
    hits = record_damage(ctx)
    kill(ctx, pet)
    amounts = {amount for source, _, amount in hits if source is pet}
    assert len(amounts) == 1
    return {"percent": 100 * amounts.pop() // 10}


@probe("Camel")
def camel(lv):
    pet, friends = P("Camel", 3, 40, lv), [dummy() for _ in range(3)]
    ctx, _, _ = battle_ctx([pet, *friends], [dummy()])
    before = snap(friends)
    ctx.damage(pet, 1)
    ctx.resolve()
    return gains(changes(friends, before))


@probe("Dodo")
def dodo(lv):
    friend, pet = dummy(), P("Dodo", 10, 2, lv)
    ctx, _, _ = battle_ctx([friend, pet], [dummy()])
    before = friend.attack
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    return {"percent": 100 * (friend.attack - before) // 10}


@probe("Dog")
def dog(lv):
    pet, new = P("Dog", 3, 2, lv), dummy()
    ctx, team, _ = shop_ctx([pet])
    before = snap([pet])
    team.add(new)
    fire(ctx, Event(Trigger.FRIEND_SUMMONED, new, team))
    return gains(changes([pet], before), targets=False)


def _repeated_hits(name, a, h, lv, trigger_for, enemies):
    pet = P(name, a, h, lv)
    ctx, team, _ = battle_ctx([pet, dummy()], enemies)
    hits = record_damage(ctx)
    fire(ctx, trigger_for(pet, team))
    hits = [hit for hit in hits if hit[0] is pet]
    assert len({amount for _, _, amount in hits}) == 1
    return {"damage": hits[0][2], "repeats": len(hits)}


@probe("Dolphin")
def dolphin(lv):
    return _repeated_hits("Dolphin", 4, 3, lv, lambda p, t: Event(Trigger.START_OF_BATTLE),
                          [dummy(1, 40), dummy(1, 45), dummy(1, 50)])


@probe("Elephant")
def elephant(lv):
    return _repeated_hits("Elephant", 3, 7, lv, lambda p, t: Event(Trigger.AFTER_ATTACK, p, t, 0), [dummy()])


@probe("Giraffe")
def giraffe(lv):
    friends, pet = [dummy() for _ in range(4)], P("Giraffe", 1, 2, lv)
    ctx, _, _ = shop_ctx([*friends, pet])
    before = snap(friends)
    fire(ctx, Event(Trigger.END_TURN))  # the engine's trigger (wiki: Start of turn)
    return gains(changes(friends, before))


@probe("Ox")
def ox(lv):
    pet = P("Ox", 1, 40, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    worked, first_gain = 0, None
    for _ in range(TRIALS):
        ahead = dummy()
        team.pets.insert(0, ahead)
        pet.perk = None
        before = pet.attack
        kill(ctx, ahead)
        if pet.perk is PERKS["Melon"]:
            worked += 1
            first_gain = pet.attack - before if first_gain is None else first_gain
    return {"attack_gain": first_gain, "uses": worked}


@probe("Rabbit")
def rabbit(lv):
    pet, friend = P("Rabbit", 1, 2, lv), dummy(1, 1)
    ctx, team, _ = shop_ctx([pet, friend])
    worked, first_gain = 0, None
    for _ in range(TRIALS):
        before = friend.health
        feed(ctx, team, ITEM_POOL["Apple"], friend)
        ctx.resolve()
        extra = friend.health - before - 1  # the Apple itself gives +1 health
        if extra:
            worked += 1
            first_gain = extra if first_gain is None else first_gain
    return {"health_gain": first_gain, "uses": worked}


@probe("Sheep")
def sheep(lv):
    pet = P("Sheep", 2, 2, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    kill(ctx, pet)
    return summon_numbers(summoned(team, []))


# --- tier 4 ----------------------------------------------------------------------------------------
@probe("Bison")
def bison(lv):
    pet = P("Bison", 4, 4, lv)
    ctx, _, _ = shop_ctx([pet, leveled(3)])
    before = snap([pet])
    fire(ctx, Event(Trigger.END_TURN))
    return gains(changes([pet], before), targets=False)


@probe("Blowfish")
def blowfish(lv):
    pet = P("Blowfish", 3, 40, lv)
    ctx, _, _ = battle_ctx([pet], [dummy() for _ in range(3)])
    hits = record_damage(ctx)
    ctx.damage(pet, 1)
    ctx.resolve()
    hits = [hit for hit in hits if hit[0] is pet]
    return {"damage": hits[0][2], "targets": len(hits)}


@probe("Deer")
def deer(lv):
    pet = P("Deer", 2, 2, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    kill(ctx, pet)
    return summon_numbers(summoned(team, []))


@probe("Hippo")
def hippo(lv):
    pet = P("Hippo", 4, 40, lv)
    ctx, team, theirs = battle_ctx([pet], [dummy(1, 1)])
    worked, first = 0, None
    for _ in range(TRIALS):
        victim = dummy(1, 1)
        theirs.pets = [victim]
        before = snap([pet])
        ctx.damage(victim, 10, source=pet)
        ctx.resolve()
        ch = changes([pet], before)
        if ch:
            worked += 1
            first = ch[0] if first is None else first
    return {"attack_gain": first[0], "health_gain": first[1], "uses": worked}


@probe("Parrot")
def parrot(lv):
    ahead, pet = make_pet("Ant", 1), P("Parrot", 4, 2, lv)
    ctx, _, _ = shop_ctx([ahead, pet])
    fire(ctx, Event(Trigger.END_TURN))
    assert pet.ability_name == "Ant"
    return {"copy_level": pet.ability_level}


@probe("Penguin")
def penguin(lv):
    pet = P("Penguin", 1, 3, lv)
    friends = [leveled(2), leveled(2), leveled(3), leveled(1)]
    ctx, _, _ = shop_ctx([pet, *friends])
    before = snap(friends)
    fire(ctx, Event(Trigger.END_TURN))  # the engine's trigger (wiki: Start of turn)
    ch = changes(friends, before)
    assert snap(friends[3:]) == before[3:], "Penguin buffed a level-1 friend"
    return gains(ch)


@probe("Skunk")
def skunk(lv):
    # Health is an integer, so one target can't pin a percentage down (33% of 50 = 16.5 -> 16).
    # Measure every health up to MAX_STAT and keep the percentages that explain every loss (floored).
    # Some neighbours can't be told apart below 50 health (98% and 99%): report the largest.
    losses = []
    for h in range(2, 51):
        target = dummy(1, h)
        ctx, _, _ = battle_ctx([P("Skunk", 3, 5, lv)], [dummy(1, 1), target])
        fire(ctx, Event(Trigger.START_OF_BATTLE))
        losses.append((h, h - target.health))
    fits = [p for p in range(101) if all(h * p // 100 == loss for h, loss in losses)]
    return {"percent": max(fits) if fits else None}


@probe("Squirrel")
def squirrel(lv):
    ctx, team, store = shop_ctx([P("Squirrel", 2, 5, lv)])
    before = store.item_slots[0].price
    fire(ctx, Event(Trigger.START_TURN))
    return {"discount": before - store.item_slots[0].price}


@probe("Turtle")
def turtle(lv):
    pet, friends = P("Turtle", 2, 5, lv), [dummy() for _ in range(4)]
    ctx, _, _ = battle_ctx([pet, *friends], [dummy()])
    kill(ctx, pet)
    melons = [f.perk is PERKS["Melon"] for f in friends]
    assert melons == sorted(melons, reverse=True), "Melon should go to the nearest friends behind"
    return {"targets": sum(melons)}


@probe("Whale")
def whale(lv):
    ahead, pet = make_pet("Ant", 1), P("Whale", 3, 7, lv)
    ctx, team, _ = battle_ctx([ahead, pet], [dummy()])
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    kill(ctx, pet)
    released = [p for p in team if p.name == "Ant"]
    return {"summon_level": released[0].level if released else 0}


# --- tier 5 ----------------------------------------------------------------------------------------
@probe("Armadillo")
def armadillo(lv):
    friend, enemy = dummy(1, 10), dummy(1, 10)
    ctx, _, _ = battle_ctx([P("Armadillo", 2, 6, lv), friend], [enemy])
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    assert friend.health == enemy.health, "Armadillo buffs ALL pets"
    return {"health_gain": friend.health - 10}


@probe("Cow")
def cow(lv):
    pet = P("Cow", 4, 6, lv)
    ctx, team, store = shop_ctx([pet])
    fire(ctx, Event(Trigger.BUY, pet, team))
    new = [s for s in store.item_slots if s]
    return {"stock_count": len(new), "price": new[0].price, "food_level": MILKS.index(new[0].item.name) + 1}


@probe("Crocodile")
def crocodile(lv):
    return _repeated_hits("Crocodile", 8, 4, lv, lambda p, t: Event(Trigger.START_OF_BATTLE),
                          [dummy(), dummy(), dummy(1, 50)])


@probe("Monkey")
def monkey(lv):
    front, pet = dummy(), P("Monkey", 1, 2, lv)
    ctx, _, _ = shop_ctx([front, dummy(), pet])
    before = snap([front])
    fire(ctx, Event(Trigger.END_TURN))
    return gains(changes([front], before), targets=False)


@probe("Rhino")
def rhino(lv):
    pet, victim, nxt = P("Rhino", 6, 40, lv), dummy(1, 1), dummy(1, 50)
    nxt.tier = 2  # not tier 1: no double damage
    ctx, _, _ = battle_ctx([pet], [victim, nxt])
    ctx.damage(victim, 10, source=pet)
    hits = record_damage(ctx)
    ctx.resolve()
    hits = [hit for hit in hits if hit[0] is pet]
    return {"damage": hits[0][2]}


@probe("Rooster")
def rooster(lv):
    pet = P("Rooster", 10, 4, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    kill(ctx, pet)
    new = summoned(team, [])
    return {"summon_count": len(new), "summon_health": new[0].health, "percent": 100 * new[0].attack // 10}


@probe("Scorpion")
def scorpion(lv):
    pet = P("Scorpion", 1, 1, lv)
    ctx, team, _ = battle_ctx([], [dummy()])
    ctx.summon(team, pet, 0)
    ctx.resolve()
    assert pet.perk is PERKS["Peanut"]
    return {}


@probe("Seal")
def seal(lv):
    pet, friends = P("Seal", 3, 8, lv), [dummy() for _ in range(4)]
    ctx, team, _ = shop_ctx([pet, *friends])
    before = snap(friends)
    feed(ctx, team, ITEM_POOL["Apple"], pet)
    ctx.resolve()
    return gains(changes(friends, before), health=False)


@probe("Shark")
def shark(lv):
    pet, friend = P("Shark", 2, 2, lv), dummy()
    ctx, _, _ = battle_ctx([friend, pet], [dummy()])
    before = snap([pet])
    kill(ctx, friend)
    return gains(changes([pet], before), targets=False)


@probe("Turkey")
def turkey(lv):
    pet, new = P("Turkey", 3, 4, lv), dummy()
    ctx, team, _ = shop_ctx([pet])
    before = snap([new])
    team.add(new)
    fire(ctx, Event(Trigger.FRIEND_SUMMONED, new, team))
    return gains(changes([new], before), targets=False)


# --- tier 6 ----------------------------------------------------------------------------------------
@probe("Boar")
def boar(lv):
    pet = P("Boar", 10, 6, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    before = snap([pet])
    fire(ctx, Event(Trigger.BEFORE_ATTACK, pet, team, 0))
    return gains(changes([pet], before), targets=False)


@probe("Cat")
def cat(lv):
    friend = dummy(1, 1)
    ctx, team, _ = shop_ctx([P("Cat", 4, 5, lv), friend])
    worked, mult = 0, None
    for _ in range(TRIALS):
        before = friend.attack
        feed(ctx, team, ITEM_POOL["Apple"], friend)  # +1/+1
        ctx.resolve()
        gained = friend.attack - before
        if gained > 1:
            worked += 1
            mult = gained if mult is None else mult
    return {"multiplier": mult, "uses": worked}


@probe("Dragon")
def dragon(lv):
    pet, friend, bought = P("Dragon", 6, 8, lv), dummy(), make_pet("Ant")
    ctx, team, _ = shop_ctx([pet, friend, bought])
    worked, first = 0, None
    for _ in range(TRIALS):
        before = snap([friend])
        fire(ctx, Event(Trigger.FRIEND_BOUGHT, bought, team))
        ch = changes([friend], before)
        if ch:
            worked += 1
            first = ch[0] if first is None else first
    return {"attack_gain": first[0], "health_gain": first[1], "uses": worked}


@probe("Fly")
def fly(lv):
    pet = P("Fly", 5, 5, lv)
    ctx, team, _ = battle_ctx([pet], [dummy()])
    worked, first = 0, None
    for _ in range(TRIALS):
        victim = dummy()
        team.pets = [pet, victim]
        kill(ctx, victim)
        new = [p for p in team if p.name == "Zombie Fly"]
        if new:
            worked += 1
            first = summon_numbers(new) if first is None else first
    return {**first, "uses": worked}


@probe("Gorilla")
def gorilla(lv):
    pet = P("Gorilla", 7, 40, lv)
    ctx, _, _ = battle_ctx([pet], [dummy()])
    worked = 0
    for _ in range(TRIALS):
        pet.perk = None
        ctx.damage(pet, 1)
        ctx.resolve()
        worked += pet.perk is PERKS["Coconut"]
    return {"uses": worked}


@probe("Leopard")
def leopard(lv):
    pet = P("Leopard", 10, 4, lv)
    ctx, _, _ = battle_ctx([pet], [dummy() for _ in range(5)])
    hits = record_damage(ctx)
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    hits = [hit for hit in hits if hit[0] is pet]
    return {"percent": 100 * hits[0][2] // 10, "targets": len({id(t) for _, t, _ in hits})}


@probe("Mammoth")
def mammoth(lv):
    pet, friends = P("Mammoth", 4, 12, lv), [dummy() for _ in range(4)]
    ctx, _, _ = battle_ctx([pet, *friends], [dummy()])
    before = snap(friends)
    kill(ctx, pet)
    ch = changes(friends, before)
    assert len(ch) == len(friends), "Mammoth buffs all friends"
    return gains(ch, targets=False)


@probe("Snake")
def snake(lv):
    front, pet = dummy(), P("Snake", 6, 6, lv)
    ctx, team, _ = battle_ctx([front, pet], [dummy(1, 50) for _ in range(5)])
    hits = record_damage(ctx)
    worked, first, per_trigger = 0, None, set()
    for _ in range(TRIALS):
        n = len(hits)
        fire(ctx, Event(Trigger.FRIEND_AHEAD_ATTACKS, front, team, 0))
        mine = [hit for hit in hits[n:] if hit[0] is pet]
        if mine:
            worked += 1
            first = mine[0][2] if first is None else first
            per_trigger.add(len(mine))
    assert len(per_trigger) == 1
    return {"damage": first, "targets": per_trigger.pop(), "uses": worked}


@probe("Tiger")
def tiger(lv):
    ahead, pet = make_pet("Mosquito", 1), P("Tiger", 6, 4, lv)
    ctx, _, _ = battle_ctx([ahead, pet], [dummy() for _ in range(5)])
    hits = record_damage(ctx)
    fire(ctx, Event(Trigger.START_OF_BATTLE))
    # A level-1 Mosquito hits one enemy; its repeat at level L hits L more.
    return {"copy_level": sum(1 for hit in hits if hit[0] is ahead) - 1}


@probe("Wolverine")
def wolverine(lv):
    pet, friends, enemy = P("Wolverine", 5, 4, lv), [dummy() for _ in range(4)], dummy(1, 50)
    ctx, _, _ = battle_ctx([pet, *friends], [enemy])
    for friend in friends:
        ctx.damage(friend, 1)
    ctx.resolve()
    return {"health_loss": 50 - enemy.health}

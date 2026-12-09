"""Pets and teams as plain JSON-able dicts, and back.

Used wherever a team leaves the process: battle records in replays, saved ghost pools, datasets.

    d = team_to_dict(team)    # {"name": ..., "max_size": 5, "pets": [{...}, ...]}
    team = team_from_dict(d)  # an equal Team (pets compare by identity, so check fields)

A pet dict holds every `Pet` field (the perk by name) plus the derived `attack`, `health` and
`level`, so analysis code can read stats without the engine. Those derived keys are ignored when
rebuilding.
"""

from dataclasses import fields

from sap.config import TEAM_SIZE
from sap.perks import PERKS
from sap.pets import Pet
from sap.team import Team

_PET_FIELDS = tuple(f.name for f in fields(Pet))
DERIVED = ("attack", "health", "level")


def pet_to_dict(pet: Pet) -> dict:
    d = {name: getattr(pet, name) for name in _PET_FIELDS}
    d["perk"] = pet.perk.name if pet.perk else None
    d["state"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in pet.state.items() if _jsonable(v)}
    d.update(attack=pet.attack, health=pet.health, level=pet.level)
    return d


def pet_from_dict(d: dict) -> Pet:
    kw = {k: v for k, v in d.items() if k in _PET_FIELDS}
    perk = kw.get("perk")
    kw["perk"] = PERKS[perk] if perk else None
    kw["state"] = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (kw.get("state") or {}).items()}
    return Pet(**kw)


def team_to_dict(team: Team) -> dict:
    return {"name": team.name, "max_size": team.max_size, "pets": [pet_to_dict(p) for p in team]}


def team_from_dict(d: dict) -> Team:
    return Team(d.get("name", "Team"), [pet_from_dict(p) for p in d["pets"]], d.get("max_size", TEAM_SIZE))


def _jsonable(v) -> bool:
    """Pet.state values are flat (ints, strings, (name, level) tuples); skip anything else."""
    if isinstance(v, (str, int, float, bool)) or v is None:
        return True
    if isinstance(v, (tuple, list)):
        return all(_jsonable(x) for x in v)
    return False

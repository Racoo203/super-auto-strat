"""Engine version: which rule set a checkpoint or ghost pool was made under.

Saved files (ghost pools, checkpoints) carry `engine_stamp()`:

    {"engine_version": ENGINE_VERSION, "engine_fingerprint": engine_fingerprint()}

and loaders call `check_engine(stored, path)` so files from different rules are never mixed
silently. The fingerprint is a short hash of the game's data (sap/data/pets.csv, ITEM_POOL,
PERKS and the constants in sap/config.py); it catches data edits even when nobody bumped the
version. Ability code (sap/abilities.py) is not hashed: bump ENGINE_VERSION by hand.

Rule: any change to pets.csv, items, perks, sap/config.py or ability behaviour needs an
ENGINE_VERSION bump.
"""

import hashlib
import warnings
from functools import cache
from pathlib import Path

# 2: Turtle Pack fidelity fixes (engine/turtle-fidelity)
# 3: level-up reward of two linked pets; observation gains a linked flag (engine/level-up-choice)
ENGINE_VERSION = 3


class EngineMismatchError(ValueError):
    """A saved file was made under a different engine (version or fingerprint)."""


class EngineVersionWarning(UserWarning):
    """A saved file has no engine stamp, or a mismatch was allowed."""


def _fingerprint_text() -> str:
    from sap import config
    from sap.items import ITEM_POOL
    from sap.perks import PERKS
    from sap.pets import DATA_FILE

    # Normalise line endings: git may check pets.csv out with CRLF on Windows and LF on Linux.
    pets = Path(DATA_FILE).read_bytes().decode("utf-8").replace("\r\n", "\n")
    items = [repr(ITEM_POOL[k]) for k in sorted(ITEM_POOL)]
    perks = [repr(PERKS[k]) for k in sorted(PERKS)]
    constants = [f"{k}={getattr(config, k)!r}" for k in sorted(vars(config)) if k.isupper()]
    return "\n".join(["[pets]", pets, "[items]", *items, "[perks]", *perks, "[config]", *constants])


@cache
def engine_fingerprint() -> str:
    """12 hex chars of sha256 over pets.csv, ITEM_POOL, PERKS and the sap/config.py constants."""
    return hashlib.sha256(_fingerprint_text().encode("utf-8")).hexdigest()[:12]


def engine_stamp() -> dict:
    return {"engine_version": ENGINE_VERSION, "engine_fingerprint": engine_fingerprint()}


def check_engine(stored: dict, source, allow_mismatch: bool = False) -> None:
    """Check a saved file's stamp (`stored`: a ghost pool header or a checkpoint dict) against
    this engine. No stamp: warn and carry on (files saved before versioning). Different version
    or fingerprint: raise EngineMismatchError, or only warn when allow_mismatch=True."""
    if "engine_version" not in stored:
        warnings.warn(f"{source} was saved before engine versioning; loading it anyway",
                      EngineVersionWarning, stacklevel=2)
        return
    have = (stored.get("engine_version"), stored.get("engine_fingerprint"))
    want = (ENGINE_VERSION, engine_fingerprint())
    if have == want:
        return
    msg = (f"{source} was made with engine version {have[0]} (fingerprint {have[1]}), this engine is "
           f"version {want[0]} (fingerprint {want[1]}): the game rules differ")
    if allow_mismatch:
        warnings.warn(msg + "; loading anyway (allow_engine_mismatch)", EngineVersionWarning, stacklevel=2)
        return
    raise EngineMismatchError(msg + ". Pass --allow-engine-mismatch (allow_engine_mismatch=True) to load it anyway.")

"""Engine version stamp (sap/version.py)."""

import re

import pytest

import sap.pets
from sap import version
from sap.version import (
    ENGINE_VERSION, EngineMismatchError, EngineVersionWarning, check_engine, engine_fingerprint, engine_stamp,
)


def test_fingerprint_is_short_hex_and_stable():
    fp = engine_fingerprint()
    assert re.fullmatch(r"[0-9a-f]{12}", fp)
    assert version._fingerprint_text() == version._fingerprint_text()
    assert engine_stamp() == {"engine_version": ENGINE_VERSION, "engine_fingerprint": fp}


def test_fingerprint_ignores_line_endings(tmp_path, monkeypatch):
    text = sap.pets.DATA_FILE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    lf, crlf = tmp_path / "lf.csv", tmp_path / "crlf.csv"
    lf.write_bytes(text.encode("utf-8"))
    crlf.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setattr(sap.pets, "DATA_FILE", lf)
    a = version._fingerprint_text()
    monkeypatch.setattr(sap.pets, "DATA_FILE", crlf)
    assert version._fingerprint_text() == a


def test_fingerprint_changes_with_the_data(tmp_path, monkeypatch):
    before = version._fingerprint_text()
    edited = tmp_path / "pets.csv"
    edited.write_bytes(sap.pets.DATA_FILE.read_bytes() + b"\n# edited\n")
    monkeypatch.setattr(sap.pets, "DATA_FILE", edited)
    assert version._fingerprint_text() != before


def test_check_engine_match_passes_silently(recwarn):
    check_engine(engine_stamp(), "x")
    assert not [w for w in recwarn if issubclass(w.category, EngineVersionWarning)]


@pytest.mark.parametrize("stored", [
    {"engine_version": ENGINE_VERSION, "engine_fingerprint": "000000000000"},
    {"engine_version": ENGINE_VERSION + 1, "engine_fingerprint": engine_fingerprint()},
], ids=["fingerprint", "version"])
def test_check_engine_mismatch_raises_unless_allowed(stored):
    with pytest.raises(EngineMismatchError, match="allow-engine-mismatch"):
        check_engine(stored, "old.jsonl")
    with pytest.warns(EngineVersionWarning, match="loading anyway"):
        check_engine(stored, "old.jsonl", allow_mismatch=True)


def test_check_engine_missing_stamp_warns():
    with pytest.warns(EngineVersionWarning, match="before engine versioning"):
        check_engine({"format": 1}, "old.jsonl")

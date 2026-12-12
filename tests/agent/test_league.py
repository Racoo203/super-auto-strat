"""The ratings league (agents/ppo/evaluation/league.py): registry, scheduling, engine checks, outputs."""

import json
import random

import pytest

pytest.importorskip("torch")  # the league plays games through agents.ppo.evaluation.evaluate

from agents.ppo.evaluation.league import League, Player, game_outcome  # noqa: E402
from agents.ppo.evaluation.ratings import expected_score  # noqa: E402
from sap.version import EngineMismatchError, engine_stamp  # noqa: E402


def test_new_league_registers_the_greedy_anchor(tmp_path):
    league = League(tmp_path)
    assert league.anchors == {"bot:greedy": 1000.0}
    assert [p.id for p in league.players] == ["bot:greedy"]
    league.add("bot:stacker")
    again = League(tmp_path)
    assert [p.id for p in again.players] == ["bot:greedy", "bot:stacker"]
    with pytest.raises(ValueError, match="already"):
        again.add("bot:stacker")
    with pytest.raises(ValueError, match="unknown bot"):
        again.add("bot:nope")


def test_anchors_are_fixed_at_creation(tmp_path):
    League(tmp_path, anchors={"bot:buy_one": 500.0}).save()
    assert League(tmp_path).anchors == {"bot:buy_one": 500.0}
    with pytest.raises(ValueError, match="anchors"):
        League(tmp_path, anchors={"bot:greedy": 1000.0})


def test_game_outcome():
    assert game_outcome(True, False) == 1.0
    assert game_outcome(False, True) == 0.5
    assert game_outcome(False, False) == 0.0


def test_opponents_are_anchors_plus_nearest(tmp_path):
    league = League(tmp_path)
    for i in range(8):
        league.add("bot:buy_one", name=f"p{i}")
    ratings = {"bot:greedy": 1000.0, **{f"p{i}": 900.0 + 50 * i for i in range(8)}}  # p0 900 ... p7 1250
    opp = league.opponents_for("p3", ratings, neighbours=3)  # p3 = 1050
    assert opp[0] == "bot:greedy"
    assert opp[1:] == ["p2", "p4", "p1"]  # 1000, 1100 (tie at 50: added first), then 950
    assert "p3" not in opp


STRENGTH = {"bot:greedy": 1000.0, **{f"p{i}": 700.0 + 100 * i for i in range(8)}}


def fake_games(league: League):
    """Replace real games with draws from known strengths (fast, deterministic)."""
    rng = random.Random(0)

    def play_direction(player, opponent, games, greedy=False):
        rows = [{"player": player, "opponent": opponent, "seed": i,
                 "outcome": float(rng.random() < expected_score(STRENGTH[player], STRENGTH[opponent])),
                 "games": games, **engine_stamp()} for i in range(games)]
        league._append(rows)
        return rows

    league.play_direction = play_direction
    league.load_model = lambda pid: None


def test_swiss_round_plays_anchor_and_neighbours_once(tmp_path):
    league = League(tmp_path)
    for i in range(8):
        league.add("bot:buy_one", name=f"p{i}")
    fake_games(league)
    n = league.play(games=10, neighbours=2, log=lambda *_: None)
    pairs = league.played_pairs()
    assert n == 10 * 2 * len(pairs)
    for i in range(8):
        assert frozenset((f"p{i}", "bot:greedy")) in pairs
        assert sum(f"p{i}" in pr for pr in pairs) >= 3  # anchor + 2 neighbours (+ others' rounds)
    assert len(pairs) < 8 + 28  # not a round robin
    assert all(p.scheduled for p in league.players if p.id != "bot:greedy")
    assert league.play(games=10, neighbours=2, log=lambda *_: None) == 0

    # a new player gets its own round; earlier rows are never rewritten
    before = league.matches_path.read_text(encoding="utf-8")
    league.add("bot:buy_one", name="late")
    STRENGTH["late"] = 1250.0
    fake_games(league)
    assert league.play(games=10, neighbours=2, log=lambda *_: None) == 10 * 2 * 3
    assert league.matches_path.read_text(encoding="utf-8").startswith(before)

    ratings = league.current_ratings()
    assert ratings["bot:greedy"] == 1000.0
    assert ratings["p7"] > ratings["p0"]


def test_league_from_another_engine_is_refused(tmp_path):
    League(tmp_path).save()
    cfg = json.loads((tmp_path / "league.json").read_text(encoding="utf-8"))
    cfg["engine_version"] -= 1
    (tmp_path / "league.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(EngineMismatchError, match="--dir"):
        League(tmp_path)


def test_match_rows_from_another_engine_are_refused(tmp_path):
    league = League(tmp_path)
    league.add("bot:stacker")
    league._append([{"player": "bot:stacker", "opponent": "bot:greedy", "outcome": 1.0, **engine_stamp()}])
    assert len(league.rows()) == 1
    league._append([{"player": "bot:stacker", "opponent": "bot:greedy", "outcome": 1.0,
                     "engine_version": engine_stamp()["engine_version"], "engine_fingerprint": "000000000000"}])
    with pytest.raises(EngineMismatchError, match="line 2"):
        league.rows()


def test_changed_checkpoint_is_refused(tmp_path):
    ck = tmp_path / "best.pt"
    ck.write_bytes(b"weights v2")
    league = League(tmp_path / "league")
    league.players.append(Player("run/best@00000000", str(ck), "checkpoint", sha256="0" * 64))
    with pytest.raises(ValueError, match="changed since it was added"):
        league.load_model("run/best@00000000")


def test_the_search_bot_plays_in_the_league(tmp_path, monkeypatch):
    from agents.baselines import BOTS, SearchBot

    class SmallSearchBot(SearchBot):  # the same bot with fast settings
        def __init__(self):
            super().__init__(beam=2, depth=4, k_ghosts=2)

    monkeypatch.setitem(BOTS, "search", SmallSearchBot)
    league = League(tmp_path)
    assert league.add("bot:search").kind == "bot"
    rows = league.play_pairing("bot:search", "bot:greedy", games=1)
    assert [(r["player"], r["opponent"]) for r in rows] == [("bot:search", "bot:greedy"), ("bot:greedy", "bot:search")]


def test_real_pairing_between_bots_records_every_game_and_battle(tmp_path):
    league = League(tmp_path)
    league.add("bot:buy_one")
    rows = league.play_pairing("bot:buy_one", "bot:greedy", games=2)
    assert [(r["player"], r["opponent"]) for r in rows] == [("bot:buy_one", "bot:greedy")] * 2 + \
        [("bot:greedy", "bot:buy_one")] * 2
    for r in rows:
        assert r["outcome"] in (0.0, 0.5, 1.0)
        assert len(r["battles"]) == r["wins"] + r["losses"] + r["draws"]
        assert r["engine_version"] == engine_stamp()["engine_version"]
    assert [r["seed"] for r in rows] == [10_000, 10_001] * 2
    assert len(league.rows()) == 4


def test_cli_add_play_and_ratings_write_both_csvs(tmp_path, capsys):
    import csv

    from agents.ppo.evaluation.league import main

    d = str(tmp_path / "league")
    assert main(["--dir", d, "add", "bot:stacker", "bot:buy_one"]) == 0
    assert main(["--dir", d, "play", "--games", "2", "--bootstrap", "20"]) == 0
    out = capsys.readouterr().out
    assert "played" in out and "bot:greedy (anchor)" in out

    with open(tmp_path / "league" / "ratings.csv", encoding="utf-8") as f:
        rows = {r["player"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"bot:greedy", "bot:stacker", "bot:buy_one"}
    assert float(rows["bot:greedy"]["elo"]) == 1000.0
    assert rows["bot:greedy"]["anchor"] == "True"
    assert int(rows["bot:stacker"]["games"]) >= 4  # 2 games each way vs greedy

    with open(tmp_path / "league" / "winrate_matrix.csv", encoding="utf-8") as f:
        matrix = list(csv.reader(f))
    header = matrix[0]
    body = {r[0]: dict(zip(header[1:], r[1:])) for r in matrix[1:]}
    assert set(header[1:]) == set(rows)
    for a in rows:
        assert body[a][a] == ""
        for b in rows:
            if a != b and body[a][b]:
                assert float(body[a][b]) + float(body[b][a]) == pytest.approx(1.0)

    matches = tmp_path / "league" / "matches.jsonl"
    n = len(matches.read_text(encoding="utf-8").splitlines())
    assert main(["--dir", d, "play", "--games", "2", "--bootstrap", "0"]) == 0  # nothing new to play
    assert len(matches.read_text(encoding="utf-8").splitlines()) == n
    assert main(["--dir", d, "ratings", "--bootstrap", "0"]) == 0

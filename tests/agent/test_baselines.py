"""Scripted baseline bots (agents/baselines): legal play, determinism, the play CLI and its ghosts."""

import json

import pytest

pytest.importorskip("torch")  # agents.baselines.play uses agents.ppo.evaluation.evaluate

from agents.baselines import BOT_SOURCE, BOTS, make_bot  # noqa: E402
from agents.baselines.play import main, play  # noqa: E402
from agents.ppo.evaluation.evaluate import Policy  # noqa: E402
from sap.env import SapEnv  # noqa: E402
from sap.ghosts import GhostPool  # noqa: E402
from sap.version import ENGINE_VERSION  # noqa: E402

SCRIPTED = sorted(set(BOTS) - {"search"})  # search is slower: tests/agent/test_search_bot.py


@pytest.mark.parametrize("name", SCRIPTED)
def test_bot_takes_only_legal_actions_and_finishes_every_game(name):
    bot = make_bot(name)
    assert isinstance(bot, Policy)
    env = SapEnv()
    for seed in range(20):
        bot.reset()
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            mask = info["action_mask"]
            action = bot.act(env, obs, mask)
            assert mask[action], f"{name} chose illegal action {action} (seed {seed})"
            obs, _, terminated, truncated, info = env.step(action)
            assert not info.get("invalid_action")
            assert not truncated, f"{name} hit the round limit (seed {seed})"
            done = terminated
        assert env.game.is_over


@pytest.mark.parametrize("name", SCRIPTED)
def test_bot_is_deterministic_per_seed(name):
    a, _ = play(name, 3, seed=7)
    b, _ = play(name, 3, seed=7)
    assert [[s.action for s in r.steps] for r in a] == [[s.action for s in r.steps] for r in b]


def test_unknown_bot_is_rejected():
    with pytest.raises(ValueError, match="unknown bot"):
        make_bot("nope")


def test_bots_are_ordered_greedy_above_buy_one():
    """A coarse sanity check of the documented win rates (docs/metrics.md)."""
    greedy, _ = play("greedy", 10, seed=0)
    floor, _ = play("buy_one", 10, seed=0)
    assert sum(r.won for r in greedy) > sum(r.won for r in floor)


def test_cli_prints_win_rates_and_saves_every_team_as_ghosts(tmp_path, capsys):
    path = tmp_path / "greedy.jsonl"
    assert main(["--bot", "greedy", "--games", "3", "--seed", "0", "--save-ghosts", str(path)]) == 0
    out = capsys.readouterr().out
    assert "game win rate" in out and "battle win rate" in out

    header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert header["engine_version"] == ENGINE_VERSION and "engine_fingerprint" in header
    assert (header["bot"], header["games"], header["seed"]) == ("greedy", 3, 0)

    records, _ = play("greedy", 3, seed=0)
    battles = sum(r.wins + r.losses + r.draws for r in records)
    pool = GhostPool.load(path)
    assert len(pool) == pool.count("frozen") == battles  # one team per battle, none evicted
    assert {g.source for _, g in pool.ghosts()} == {BOT_SOURCE}


def test_head_to_head_between_bots_reuses_a_prebuilt_pool():
    from agents.ppo.evaluation.evaluate import h2h_ghosts, head_to_head

    def key(records):
        return [(r.seed, r.won, r.wins, r.losses, r.draws, [s.action for s in r.steps]) for r in records]

    fresh = head_to_head(make_bot("greedy"), make_bot("buy_one"), 3, seed=0)
    pool = h2h_ghosts(make_bot("buy_one"), 3, seed=0)
    reused = head_to_head(make_bot("greedy"), None, 3, seed=0, pool=pool)
    assert key(fresh) == key(reused)
    assert key(reused) == key(head_to_head(make_bot("greedy"), None, 3, seed=0, pool=pool))  # pool unchanged

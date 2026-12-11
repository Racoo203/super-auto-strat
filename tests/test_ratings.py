"""Bradley-Terry and TrueSkill ratings (agents/ppo/evaluation/ratings.py) on synthetic data."""

import itertools
import math
import random

import pytest

from agents.ppo.evaluation.ratings import (
    MatchResult,
    RatingError,
    TrueSkill,
    bootstrap_ci,
    expected_score,
    fit_bradley_terry,
    score_table,
)

TRUE = {"bot:greedy": 1000.0, "a": 800.0, "b": 1200.0, "c": 1400.0}


def simulate(strengths: dict[str, float], games_per_pair: int, seed: int = 0, draw_rate: float = 0.0):
    rng = random.Random(seed)
    out = []
    for p, q in itertools.combinations(sorted(strengths), 2):
        e = expected_score(strengths[p], strengths[q])
        for _ in range(games_per_pair):
            u = rng.random()
            if u < draw_rate:
                o = 0.5
            else:
                o = 1.0 if rng.random() < e else 0.0
            out.append(MatchResult(p, q, o) if rng.random() < 0.5 else MatchResult(q, p, 1 - o))
    return out


def test_fit_recovers_known_strengths():
    fit = fit_bradley_terry(simulate(TRUE, 2000))
    assert fit["bot:greedy"] == 1000.0
    for p, r in TRUE.items():
        assert fit[p] == pytest.approx(r, abs=25), p


def test_fit_recovers_strengths_with_draws():
    fit = fit_bradley_terry(simulate(TRUE, 2000, seed=1, draw_rate=0.2))
    # a random draw pulls every expected score towards 0.5, so the spread shrinks; the order holds
    assert sorted(fit, key=fit.get) == ["a", "bot:greedy", "b", "c"]


def test_anchor_is_held_and_shift_moves_everyone():
    results = simulate(TRUE, 200, seed=2)
    base = fit_bradley_terry(results)
    shifted = fit_bradley_terry(results, anchors={"bot:greedy": 1500.0})
    assert shifted["bot:greedy"] == 1500.0
    for p in TRUE:
        assert shifted[p] - base[p] == pytest.approx(500.0, abs=1e-6)


def test_custom_anchor_player():
    fit = fit_bradley_terry(simulate(TRUE, 500, seed=3), anchors={"a": 0.0})
    assert fit["a"] == 0.0
    assert fit["bot:greedy"] == pytest.approx(200, abs=40)


def test_two_anchors_are_both_held():
    fit = fit_bradley_terry(simulate(TRUE, 500, seed=4), anchors={"bot:greedy": 1000.0, "c": 1400.0})
    assert fit["bot:greedy"] == 1000.0 and fit["c"] == 1400.0
    assert 1000 < fit["b"] < 1400


def test_draw_counts_as_half_a_win():
    results = [MatchResult("x", "bot:greedy", 0.5)] * 10
    assert fit_bradley_terry(results)["x"] == pytest.approx(1000.0, abs=1e-6)
    results = [MatchResult("x", "bot:greedy", 1)] * 3 + [MatchResult("x", "bot:greedy", 0)]
    # 3 of 4 -> 10^(d/400) = 3 -> d = 400 log10(3)
    assert fit_bradley_terry(results)["x"] == pytest.approx(1000 + 400 * math.log10(3), abs=1e-4)


def test_perfect_record_needs_a_prior():
    results = [MatchResult("x", "bot:greedy", 1)] * 3
    with pytest.raises(RatingError, match="every game"):
        fit_bradley_terry(results)
    r = fit_bradley_terry(results, prior_sd=400)
    assert 1000 < r["x"] < 2000


def test_disconnected_player_is_refused():
    results = [MatchResult("x", "bot:greedy", 1), MatchResult("x", "bot:greedy", 0),
               MatchResult("y", "z", 1), MatchResult("y", "z", 0)]
    with pytest.raises(RatingError, match="links"):
        fit_bradley_terry(results)


def test_no_anchor_is_refused():
    with pytest.raises(RatingError, match="anchor"):
        fit_bradley_terry([MatchResult("x", "y", 1)], anchors={})


def test_prior_shrinks_towards_anchor_mean():
    results = simulate(TRUE, 30, seed=5)
    mle = fit_bradley_terry(results)
    tight = fit_bradley_terry(results, prior_sd=50)
    assert abs(tight["c"] - 1000) < abs(mle["c"] - 1000)


def test_bootstrap_ci_contains_truth_and_narrows():
    small = bootstrap_ci(simulate(TRUE, 100, seed=6), n=100, seed=0)
    large = bootstrap_ci(simulate(TRUE, 800, seed=6), n=100, seed=0)
    for p in ("a", "b", "c"):
        lo, hi = large[p]
        assert lo <= TRUE[p] <= hi, (p, lo, hi)
        assert hi - lo < small[p][1] - small[p][0]
    assert large["bot:greedy"] == (1000.0, 1000.0)


def test_trueskill_win_matches_reference():
    ts = TrueSkill()
    ts.rate("x", "y", 1)
    (mu_x, s_x), (mu_y, s_y) = ts.get("x"), ts.get("y")
    # reference values of the trueskill package: rate_1vs1(Rating(), Rating())
    assert (mu_x, s_x) == (pytest.approx(29.396, abs=1e-3), pytest.approx(7.171, abs=1e-3))
    assert (mu_y, s_y) == (pytest.approx(20.604, abs=1e-3), pytest.approx(7.171, abs=1e-3))
    ts2 = TrueSkill()
    ts2.rate("y", "x", 0)  # the same game seen from the loser
    assert ts2.get("x") == pytest.approx(ts.get("x")) and ts2.get("y") == pytest.approx(ts.get("y"))


def test_trueskill_draw_matches_reference():
    ts = TrueSkill()
    ts.rate("x", "y", 0.5)
    for p in ("x", "y"):
        mu, s = ts.get(p)
        assert mu == pytest.approx(25.0, abs=1e-3) and s == pytest.approx(6.458, abs=1e-3)


def test_trueskill_orders_known_strengths_and_shrinks_sigma():
    results = simulate(TRUE, 200, seed=7)
    random.Random(0).shuffle(results)
    ts = TrueSkill().rate_all(results)
    order = sorted(TRUE, key=lambda p: ts.get(p)[0])
    assert order == ["a", "bot:greedy", "b", "c"]
    assert all(ts.get(p)[1] < 25 / 3 / 2 for p in TRUE)
    assert ts.conservative("c") == pytest.approx(ts.get("c")[0] - 3 * ts.get("c")[1])


def test_score_table_is_symmetric():
    t = score_table([MatchResult("x", "y", 1), MatchResult("y", "x", 0.5)])
    assert t["x", "y"] == (0.75, 2)
    assert t["y", "x"] == (0.25, 2)

"""Skill ratings from game results: Bradley-Terry (Elo scale) and online TrueSkill.

A result is one game: `MatchResult(player, opponent, outcome)`, where outcome is the player's
score: 1 (won), 0.5 (draw), 0 (lost). Both models only use these scores; how a game is played
(agents/ppo/evaluation/league.py: a player against the opponent's ghosts) is up to the caller.

Bradley-Terry (`fit_bradley_terry`): P(A beats B) = 1 / (1 + 10^((r_B - r_A) / 400)), the Elo
scale. A draw counts as half a win and half a loss. Ratings are only defined up to a shift, so
anchor players are held at fixed ratings (default: the scripted greedy bot at 1000) and the
others are fitted by maximum likelihood (Newton-Raphson). `prior_sd` adds a Gaussian prior
(in Elo points, centred on the anchors' mean) that keeps perfect records finite; without it the
fit is pure MLE and refuses inputs where the MLE does not exist. `bootstrap_ci` resamples games.

TrueSkill (`TrueSkill`): the two-player update of Herbrich et al. 2006 with draws, the defaults
of the `trueskill` package (mu 25, sigma 25/3, beta sigma/2, tau sigma/100, draw probability
0.10). Online: the order of the games matters, unlike Bradley-Terry.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

ELO_SCALE = 400 / math.log(10)  # Elo points per natural-log odds unit
DEFAULT_ANCHORS = {"bot:greedy": 1000.0}


@dataclass(frozen=True)
class MatchResult:
    player: str
    opponent: str
    outcome: float  # the player's score: 1 won, 0.5 draw, 0 lost


class RatingError(ValueError):
    """The results don't determine the ratings (no anchor, disconnected player, perfect record)."""


def expected_score(r_a: float, r_b: float) -> float:
    """P(A beats B) under Bradley-Terry on the Elo scale."""
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400))


def _connected_to_anchors(results: Sequence[MatchResult], anchors: set[str]) -> set[str]:
    edges = defaultdict(set)
    for m in results:
        edges[m.player].add(m.opponent)
        edges[m.opponent].add(m.player)
    seen = {a for a in anchors if a in edges}
    stack = list(seen)
    while stack:
        for nb in edges[stack.pop()]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen


def fit_bradley_terry(
    results: Sequence[MatchResult],
    anchors: dict[str, float] | None = None,
    prior_sd: float | None = None,
    *,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> dict[str, float]:
    """Maximum-likelihood Bradley-Terry ratings (Elo scale) of every player in `results`.

    `anchors` {player: rating} are held fixed (default greedy = 1000); every other player must be
    linked to an anchor by a chain of games. With `prior_sd` (Elo points) the fit is a MAP
    estimate under a Gaussian prior centred on the anchors' mean rating. Without it, a player
    whose games are all wins or all losses has no finite MLE: RatingError.
    """
    anchors = dict(DEFAULT_ANCHORS if anchors is None else anchors)
    if not anchors:
        raise RatingError("need at least one anchor player (ratings are only defined up to a shift)")
    players = sorted({m.player for m in results} | {m.opponent for m in results})
    for m in results:
        if m.player == m.opponent:
            raise RatingError(f"{m.player} plays itself")
        if m.outcome not in (0, 0.5, 1):
            raise RatingError(f"outcome must be 0, 0.5 or 1, got {m.outcome!r}")
    free = [p for p in players if p not in anchors]
    out = {a: float(r) for a, r in anchors.items() if a in players}
    if not free:
        return out
    linked = _connected_to_anchors(results, set(anchors))
    if unlinked := [p for p in free if p not in linked]:
        raise RatingError(f"no chain of games links {unlinked} to an anchor ({sorted(anchors)})")

    # aggregate per ordered pair: games and score of the first player
    games, score = defaultdict(float), defaultdict(float)
    for m in results:
        games[m.player, m.opponent] += 1
        score[m.player, m.opponent] += m.outcome
    if prior_sd is None:
        totals, points = defaultdict(float), defaultdict(float)
        for (a, b), n in games.items():
            totals[a] += n; points[a] += score[a, b]
            totals[b] += n; points[b] += n - score[a, b]
        if perfect := [p for p in free if points[p] in (0, totals[p])]:
            raise RatingError(f"{perfect} won or lost every game: no finite maximum-likelihood rating "
                              "(play more games or pass prior_sd)")

    idx = {p: i for i, p in enumerate(free)}
    fixed = {a: r / ELO_SCALE for a, r in anchors.items()}
    mean = float(np.mean(list(anchors.values()))) / ELO_SCALE
    prec = 0.0 if prior_sd is None else (ELO_SCALE / prior_sd) ** 2
    pairs = [(a, b, n, score[a, b]) for (a, b), n in games.items()]

    def strength(p, s):
        return s[idx[p]] if p in idx else fixed[p]

    def loglik_grad_hess(s):
        ll = -0.5 * prec * float(np.sum((s - mean) ** 2))
        g = -prec * (s - mean)
        h = -prec * np.eye(len(s))
        for a, b, n, w in pairs:
            d = strength(a, s) - strength(b, s)
            p = 1.0 / (1.0 + math.exp(-d))
            ll += w * -math.log1p(math.exp(-d)) + (n - w) * -math.log1p(math.exp(d))
            r, c = w - n * p, n * p * (1 - p)
            ia, ib = idx.get(a), idx.get(b)
            if ia is not None:
                g[ia] += r; h[ia, ia] -= c
            if ib is not None:
                g[ib] -= r; h[ib, ib] -= c
            if ia is not None and ib is not None:
                h[ia, ib] += c; h[ib, ia] += c
        return ll, g, h

    s = np.full(len(free), mean)
    ll, g, h = loglik_grad_hess(s)
    for _ in range(max_iter):
        step = np.linalg.solve(h, -g)
        t = 1.0
        while True:  # backtracking: never accept a step that lowers the likelihood
            ll_new, g_new, h_new = loglik_grad_hess(s + t * step)
            if ll_new >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        s = s + t * step
        done = abs(ll_new - ll) < tol and float(np.max(np.abs(t * step))) < 1e-7
        ll, g, h = ll_new, g_new, h_new
        if done:
            break
    else:
        raise RatingError(f"Bradley-Terry fit did not converge in {max_iter} iterations "
                          "(a group of players may win every game against the rest; pass prior_sd)")
    out.update({p: float(s[i] * ELO_SCALE) for p, i in idx.items()})
    return out


def bootstrap_ci(
    results: Sequence[MatchResult],
    anchors: dict[str, float] | None = None,
    prior_sd: float | None = None,
    *,
    n: int = 200,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap interval of each player's rating: resample the games with
    replacement `n` times and refit. Resamples the fit refuses (e.g. a player missing from the
    sample, or a perfect record without a prior) are skipped; a player rated in fewer than half
    of the resamples gets (nan, nan)."""
    results = list(results)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n):
        sample = [results[i] for i in rng.integers(0, len(results), len(results))]
        try:
            fit = fit_bradley_terry(sample, anchors, prior_sd)
        except RatingError:
            continue
        for p, r in fit.items():
            draws[p].append(r)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    players = {m.player for m in results} | {m.opponent for m in results}
    out = {}
    for p in sorted(players):
        d = draws.get(p, [])
        out[p] = (float(np.percentile(d, lo)), float(np.percentile(d, hi))) if len(d) >= n / 2 else (math.nan, math.nan)
    return out


_N = NormalDist()


class TrueSkill:
    """Online two-player TrueSkill with draws. Players start at (mu, sigma) on first sight.

    `rate(player, opponent, outcome)` updates both after one game (outcome = player's score).
    The conservative skill mu - 3 sigma is what PBT-style selection should rank by.
    """

    def __init__(self, mu: float = 25.0, sigma: float = 25.0 / 3, beta: float | None = None,
                 tau: float | None = None, draw_probability: float = 0.10):
        self.mu0, self.sigma0 = mu, sigma
        self.beta = sigma / 2 if beta is None else beta
        self.tau = sigma / 100 if tau is None else tau
        self.draw_probability = draw_probability
        self.players: dict[str, tuple[float, float]] = {}

    def get(self, player: str) -> tuple[float, float]:
        return self.players.get(player, (self.mu0, self.sigma0))

    def conservative(self, player: str) -> float:
        mu, sigma = self.get(player)
        return mu - 3 * sigma

    def ratings(self) -> dict[str, tuple[float, float]]:
        return dict(self.players)

    def rate(self, player: str, opponent: str, outcome: float) -> None:
        if outcome == 0.5:
            self._update(player, opponent, draw=True)
        elif outcome == 1:
            self._update(player, opponent, draw=False)
        elif outcome == 0:
            self._update(opponent, player, draw=False)
        else:
            raise ValueError(f"outcome must be 0, 0.5 or 1, got {outcome!r}")

    def rate_all(self, results: Iterable[MatchResult]) -> "TrueSkill":
        for m in results:
            self.rate(m.player, m.opponent, m.outcome)
        return self

    def _update(self, a: str, b: str, draw: bool) -> None:
        """a beat b (or drew with b, if draw)."""
        (mu_a, s_a), (mu_b, s_b) = self.get(a), self.get(b)
        var_a, var_b = s_a ** 2 + self.tau ** 2, s_b ** 2 + self.tau ** 2  # dynamics before the game
        c = math.sqrt(2 * self.beta ** 2 + var_a + var_b)
        eps = _N.inv_cdf((self.draw_probability + 1) / 2) * math.sqrt(2) * self.beta / c
        t = (mu_a - mu_b) / c
        if draw:
            denom = _N.cdf(eps - t) - _N.cdf(-eps - t)
            v = (_N.pdf(-eps - t) - _N.pdf(eps - t)) / denom
            w = v ** 2 + ((eps - t) * _N.pdf(eps - t) + (eps + t) * _N.pdf(eps + t)) / denom
        else:
            v = _N.pdf(t - eps) / _N.cdf(t - eps)
            w = v * (v + t - eps)
        self.players[a] = (mu_a + var_a / c * v, math.sqrt(var_a * (1 - var_a / c ** 2 * w)))
        self.players[b] = (mu_b - var_b / c * v, math.sqrt(var_b * (1 - var_b / c ** 2 * w)))


def score_table(results: Iterable[MatchResult]) -> dict[tuple[str, str], tuple[float, int]]:
    """{(a, b): (mean score of a against b, games)} over both directions, for every pair that met."""
    games, score = defaultdict(int), defaultdict(float)
    for m in results:
        games[m.player, m.opponent] += 1
        score[m.player, m.opponent] += m.outcome
        games[m.opponent, m.player] += 1
        score[m.opponent, m.player] += 1 - m.outcome
    return {k: (score[k] / n, n) for k, n in games.items()}

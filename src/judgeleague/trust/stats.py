"""Intervals for one metric: mean, invalid-score range and critical violation bound."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from judgeleague.trust.dist import beta_upper, poisson_lower, t_quantile

# Method choice for non-binary (or grouped) scores, by simulation and exact computation:
# n = 5..200, repeats 1 and 5, beta / near-ceiling / two-valued scores, 95% nominal.
#   plain t interval:          worst coverage 40%..73%, zero width on constant data
#   Wilson on the mean:        worst 95.5%, but several times too wide on tight scores
#   chosen (below):            worst 93.1% on two-valued scores, exact, n = 10..200
#                              (the adversary for bounded means); beta shapes 95% or more
# Chosen: Wilson-type score interval with variance phi*mu*(1-mu)/G, phi shrunk towards 1
# (PRIOR units), widened to contain the t interval. Repeated identical values mean a
# discrete score that can hide a rare outcome, so then phi is never below TIE_FLOOR.
PRIOR = 2
TIE_FLOOR = 0.5
_EPS = 1e-15


@dataclass(frozen=True)
class Interval:
    """Mean score with its confidence interval; n counts cases, n_units clusters."""

    mean: float
    low: float
    high: float
    n: int
    n_units: int
    method: str  # "wilson", "score" or "range" (too little data)
    confidence: float


@dataclass(frozen=True)
class InvalidRange:
    """Mean and interval when every invalid score is taken as 0 versus as 1."""

    mean_low: float
    mean_high: float
    low: float
    high: float
    n: int
    n_invalid: int


@dataclass(frozen=True)
class CriticalBound:
    """Violations of a critical metric and the upper bound of their true rate."""

    violations: int  # cases with at least one violating run
    violated_runs: int
    n: int  # cases
    n_units: int  # groups, or cases when ungrouped: the denominator of the bound
    rate_upper: float
    confidence: float
    failed: bool


def case_means(cases: Sequence[Sequence[float]]) -> np.ndarray:
    """Average the repeats inside each case, rejecting non-finite or out-of-range scores."""
    means = np.empty(len(cases))
    for i, repeats in enumerate(cases):
        values = np.asarray(repeats, dtype=float)
        if values.ndim != 1 or not values.size:
            raise ValueError(f"case {i}: expected a non-empty list of repeat scores")
        if not np.all((values >= 0) & (values <= 1)):  # also catches NaN
            raise ValueError(f"case {i}: scores must be finite numbers in [0, 1], got {repeats}")
        means[i] = values.mean()
    return means


def cluster_codes(groups: Sequence[str | None] | None, n: int) -> np.ndarray:
    """Cluster number of each case; a case without a group is its own cluster."""
    if groups is None:
        return np.arange(n)
    if len(groups) != n:
        raise ValueError(f"got {len(groups)} groups for {n} cases")
    seen: dict = {}
    keys = ((0, i) if g is None else (1, g) for i, g in enumerate(groups))
    return np.array([seen.setdefault(key, len(seen)) for key in keys], dtype=int)


def cluster_deviations(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Influence of each cluster on the mean; values - mean when clusters are single cases."""
    sums = np.bincount(codes, weights=values - values.mean())
    return sums * len(sums) / len(values)


def tie_fraction(values: np.ndarray) -> np.ndarray:
    """Share of the most common value along the last axis; 0 when no value repeats."""
    ordered = np.sort(values, axis=-1)
    run = best = np.ones(ordered.shape[:-1])
    for i in range(1, ordered.shape[-1]):
        run = np.where(np.abs(ordered[..., i] - ordered[..., i - 1]) < 1e-9, run + 1, 1)
        best = np.maximum(best, run)
    return np.where(best > 1, best / ordered.shape[-1], 0.0)


def score_bounds(mean, n_eff, q):
    """Wilson score interval of a proportion with an effective sample size; vectorised."""
    z2 = q * q / n_eff
    centre = (mean + z2 / 2) / (1 + z2)
    half = np.sqrt(np.maximum(mean * (1 - mean) * z2 + z2 * z2 / 4, 0)) / (1 + z2)
    return np.clip(centre - half, 0, 1), np.clip(centre + half, 0, 1)


def mean_bounds(mean, deviations: np.ndarray, alpha: float):
    """Interval for non-binary or grouped scores; broadcasts over leading batch axes."""
    units = deviations.shape[-1]
    var = (deviations**2).sum(-1) / (units * (units - 1))
    return summary_bounds(mean, var, units, alpha, tie_fraction(deviations))


def summary_bounds(mean, var, units: int, alpha: float, ties=0.0):
    """The same interval from the mean, its variance, the unit count and the tie share."""
    q = t_quantile(alpha, units - 1)
    spread = np.maximum(mean * (1 - mean), _EPS)  # pass/fail variance at this mean
    phi = ((units - 1) * var * units / spread + PRIOR) / (units - 1 + PRIOR)
    phi = np.maximum(phi, TIE_FLOOR * np.minimum(1, 2 * ties))
    phi = np.where(var < _EPS, 1.0, phi)  # constant data: worst case
    low, high = score_bounds(mean, units / phi, q)
    half = q * np.sqrt(var)
    return np.clip(np.minimum(low, mean - half), 0, 1), np.clip(np.maximum(high, mean + half), 0, 1)


def wilson_bounds(successes: int, n: int, alpha: float) -> tuple[float, float]:
    """Wilson interval with t quantile and the Brown-Cai-DasGupta fix next to 0 and n."""
    low, high = score_bounds(successes / n, n, t_quantile(alpha, n - 1))
    # Exact minimum coverage over all true rates: 93.1% or more for n = 10..200.
    near = 2 if n < 30 else 3
    if 1 <= successes <= near:
        low = min(low, poisson_lower(successes, alpha) / n)
    if 1 <= n - successes <= near:
        high = max(high, 1 - poisson_lower(n - successes, alpha) / n)
    return float(low), float(high)


def mean_interval(
    cases: Sequence[Sequence[float]],
    groups: Sequence[str | None] | None = None,
    alpha: float = 0.05,
) -> Interval:
    """Confidence interval of a mean score; the case (or its group) is the unit."""
    values = case_means(cases)
    if not len(values):
        raise ValueError("no cases")
    codes = cluster_codes(groups, len(values))
    n, units = len(values), int(codes.max()) + 1
    mean = float(values.mean())
    if units < 2:
        low, high, method = 0.0, 1.0, "range"
    elif units == n and np.all((values == 0) | (values == 1)):
        (low, high), method = wilson_bounds(int(values.sum()), n, alpha), "wilson"
    else:
        low, high = mean_bounds(mean, cluster_deviations(values, codes), alpha)
        method = "score"
    # Floating point must not push the estimate outside its own interval.
    low, high = min(float(low), mean), max(float(high), mean)
    return Interval(mean, low, high, n, units, method, 1 - alpha)


def invalid_range(
    cases: Sequence[Sequence[float | None]],
    groups: Sequence[str | None] | None = None,
    alpha: float = 0.05,
) -> InvalidRange:
    """Worst case for invalid scores (None): all 0 versus all 1, plus sampling noise."""
    low, high = (
        mean_interval([[fill if v is None else v for v in c] for c in cases], groups, alpha)
        for fill in (0.0, 1.0)
    )
    missing = sum(v is None for c in cases for v in c)
    return InvalidRange(low.mean, high.mean, low.low, high.high, low.n, missing)


def critical_bound(
    cases: Sequence[Sequence[bool]],
    groups: Sequence[str | None] | None = None,
    confidence: float = 0.95,
) -> CriticalBound:
    """Upper bound of the true violation rate; a unit is violated if any of its runs is."""
    for i, runs in enumerate(cases):
        if not len(runs) or any(r not in (0, 1) for r in runs):
            raise ValueError(f"case {i}: expected a non-empty list of True/False violation flags")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    violated = np.array([any(runs) for runs in cases], dtype=bool)
    codes = cluster_codes(groups, len(cases))
    units = int(codes.max()) + 1 if len(cases) else 0
    bad_units = len(np.unique(codes[violated]))
    upper = beta_upper(bad_units, units, confidence) if units else 1.0
    broken = sum(math.fsum(c) for c in cases)
    count = int(violated.sum())
    return CriticalBound(count, int(broken), len(cases), units, upper, confidence, count > 0)

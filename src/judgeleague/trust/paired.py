"""Paired comparison of two runs by case id, and Holm correction over metrics."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from typing import Literal

import numpy as np

from judgeleague.trust.dist import binom_cdf, bisect, t_pvalue, t_quantile
from judgeleague.trust.stats import case_means, cluster_codes, cluster_deviations, tie_fraction

# Non-binary, repeated or grouped data, by simulation (n = 10/20/50, 95% nominal):
#   paired t interval:                        worst coverage 40%, zero width on ties
#   chosen (t, plus one pseudo flip each way when differences tie, widened to Hall's
#   skewness-corrected t):                    worst 94%; type I error at most 5%
#   Known dips: n = 10 with extreme one-sided skew 87%; every case flipping by +/-1 86%.
#   Pseudo flips are as large as the largest observed difference. Full +/-1 flips would also
#   guard against a rare large loss that the sample happens to miss, but they cut the power
#   on 0.25-step scores from 79% to 17% (n = 50, 5 repeats, true gain 0.1).
# Single-run binary data: exact McNemar with Tango's score interval at the t quantile.
# Exact coverage is 93% or more except when nearly all pairs flip the same way (true
# difference beyond +/-0.95 at n = 10: 90%).
# Type I error cannot exceed 1 - coverage, because p >= the interval's own p-value.
# The interval follows the verdict's evidence: p is the larger of the test's p-value
# and the interval's, and the interval is stretched to 0 whenever p >= alpha.
_EXACT_FLIPS = 16
_DRAWS = 20_000

Outcome = Literal["better", "worse", "inconclusive"]


@dataclass(frozen=True)
class Comparison:
    """Candidate minus baseline over the cases present in both runs."""

    difference: float
    low: float
    high: float
    p_value: float
    verdict: Outcome
    n: int
    n_units: int
    mean_baseline: float
    mean_candidate: float
    improved: int
    worsened: int
    only_baseline: tuple[str, ...]
    only_candidate: tuple[str, ...]
    method: str  # "mcnemar", "paired" or "range" (too little data)
    confidence: float
    sd_diff: float  # per-case differences; input of the sample size planner, as are these two
    discordance: float  # share of cases that differ
    tie_fraction: float  # share of cases at the most common difference (0 if all distinct)
    p_adjusted: float | None = None
    diffs: tuple[float, ...] = field(default=(), repr=False)
    codes: tuple[int, ...] = field(default=(), repr=False)


def paired_bounds(mean, deviations: np.ndarray, alpha: float):
    """(low, high, weakest statistic) of a mean difference; broadcasts over batch axes."""
    units = deviations.shape[-1]
    q = t_quantile(alpha, units - 1)
    squares = (deviations**2).sum(-1)
    var = squares / (units * (units - 1))
    # Ties mean a discrete difference that may hide a rare flip: add one of each sign, as
    # large as the largest seen. Full +/-1 flips would hide most real changes of graded scores.
    weight = np.minimum(1, 2 * tie_fraction(deviations))
    largest = np.abs(np.expand_dims(mean, -1) + deviations).max(-1)
    largest = np.where(largest > 1e-12, np.minimum(largest, 1), 1.0)
    pseudo = 2 * weight * (largest**2 + mean**2) / units
    padded = np.sqrt((var * (units - 1) + pseudo) / (units - 1 + 2 * weight))
    se = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = (deviations**3).mean(-1) / (squares / units) ** 1.5
        skew = np.where((var > 1e-15) & (np.abs(skew) > 1e-6), skew, 1e-6)
        a, shift = skew / math.sqrt(units), skew / (6 * math.sqrt(units))

        def invert(value):  # inverse of Hall's monotone transformation
            return 3 / a * (np.cbrt(1 + a * (value - shift)) - 1)

        low = np.minimum(mean - q * padded, mean - invert(q) * se)
        high = np.maximum(mean + q * padded, mean - invert(-q) * se)
        t = np.where(var > 1e-15, mean / se, np.where(mean == 0, 0.0, np.inf * np.sign(mean)))
        hall = np.where(np.isfinite(t), t + a * t**2 / 3 + a**2 * t**3 / 27 + shift, np.inf)
        plain = np.where(padded > 0, np.abs(mean) / padded, np.inf)
    return np.clip(low, -1, 1), np.clip(high, -1, 1), np.minimum(plain, np.abs(hall))


def sign_flip_pvalue(sums: np.ndarray) -> float:
    """Two-sided randomisation test that each cluster's difference is as likely negated."""
    sums = sums[np.abs(sums) > 1e-12]
    observed = abs(sums.sum()) - 1e-9
    if len(sums) <= _EXACT_FLIPS:
        totals = np.zeros(1)
        for value in sums:
            totals = np.concatenate((totals + value, totals - value))
        return float(np.mean(np.abs(totals) >= observed))
    rng, hits = np.random.default_rng(0), 0
    for _ in range(_DRAWS // 1000):
        signs = rng.integers(0, 2, (1000, len(sums)), dtype=np.int8)
        hits += int(np.sum(np.abs(2 * (signs @ sums) - sums.sum()) >= observed))
    return (hits + 1) / (_DRAWS + 1)


def mcnemar_pvalue(gains: int, losses: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    return min(1.0, 2 * binom_cdf(min(gains, losses), gains + losses, 0.5))


def tango_bounds(gains: int, losses: int, n: int, q: float) -> tuple[float, float]:
    """Tango's score interval for a difference of paired proportions."""

    def score(delta: float) -> float:
        b = -gains - losses + (2 * n - gains + losses) * delta
        root = math.sqrt(max(b * b + 8 * n * losses * delta * (1 - delta), 0))
        variance = n * (2 * (root - b) / (4 * n) + delta * (1 - delta))
        excess = gains - losses - n * delta
        if variance > 0:
            return excess / math.sqrt(variance)
        return 0.0 if abs(excess) < 1e-9 else math.copysign(math.inf, excess)

    centre = (gains - losses) / n
    low = bisect(lambda d: score(d) > q, -1.0, centre, 60)
    high = bisect(lambda d: score(d) >= -q, centre, 1.0, 60)
    return max(low, -1.0), min(high, 1.0)


def _infer(diffs: np.ndarray, codes: np.ndarray, method: str, alpha: float):
    """(low, high, p, verdict) for per-case differences."""
    n, mean = len(diffs), float(diffs.mean()) if len(diffs) else 0.0
    if method == "range":
        return -1.0, 1.0, 1.0, "inconclusive"
    units = int(codes.max()) + 1
    if method == "mcnemar":
        gains, losses = int(np.sum(diffs > 0)), int(np.sum(diffs < 0))
        p = mcnemar_pvalue(gains, losses)
        q = t_quantile(alpha, n - 1)
        if p < alpha:  # the exact test rejects: the score interval must exclude 0 too
            at_zero = abs(gains - losses) / math.sqrt(gains + losses)
            if q >= at_zero:  # small n: fall back to the normal quantile
                q = min(NormalDist().inv_cdf(1 - alpha / 2), at_zero * (1 - 1e-9))
        low, high = tango_bounds(gains, losses, n, q)
    else:
        deviations = cluster_deviations(diffs, codes)
        low, high, statistic = (float(x) for x in paired_bounds(mean, deviations, alpha))
        flips = sign_flip_pvalue(np.bincount(codes, weights=diffs))
        p = max(flips, t_pvalue(statistic, units - 1))
    low, high = min(low, mean), max(high, mean)
    if p >= alpha:
        return min(low, 0.0), max(high, 0.0), p, "inconclusive"
    return low, high, p, "better" if mean > 0 else "worse"


def compare_paired(
    baseline: Mapping[str, Sequence[float]],
    candidate: Mapping[str, Sequence[float]],
    groups: Mapping[str, str | None] | None = None,
    alpha: float = 0.05,
) -> Comparison:
    """Compare repeat scores per case id; unmatched ids are reported, not used."""
    ids = sorted(baseline.keys() & candidate.keys())
    before = case_means([baseline[i] for i in ids])
    after = case_means([candidate[i] for i in ids])
    diffs = after - before
    diffs[np.abs(diffs) < 1e-12] = 0.0  # averaging repeats leaves rounding dust
    codes = cluster_codes(None if groups is None else [groups.get(i) for i in ids], len(ids))
    n, units = len(ids), int(codes.max()) + 1 if ids else 0
    binary = units == n and all(np.isin(x, (0, 1)).all() for x in (before, after))
    method = "range" if units < 2 else "mcnemar" if binary else "paired"
    low, high, p, verdict = _infer(diffs, codes, method, alpha)
    return Comparison(
        difference=float(diffs.mean()) if n else 0.0,
        low=low,
        high=high,
        p_value=p,
        verdict=verdict,
        n=n,
        n_units=units,
        mean_baseline=float(before.mean()) if n else 0.0,
        mean_candidate=float(after.mean()) if n else 0.0,
        improved=int(np.sum(diffs > 0)),
        worsened=int(np.sum(diffs < 0)),
        only_baseline=tuple(sorted(baseline.keys() - candidate.keys())),
        only_candidate=tuple(sorted(candidate.keys() - baseline.keys())),
        method=method,
        confidence=1 - alpha,
        sd_diff=float(diffs.std(ddof=1)) if n > 1 else 0.0,
        discordance=float(np.mean(diffs != 0)) if n else 0.0,
        tie_fraction=float(tie_fraction(diffs)) if n else 0.0,
        diffs=tuple(diffs.tolist()),
        codes=tuple(codes.tolist()),
    )


def holm(comparisons: Mapping[str, Comparison], alpha: float = 0.05) -> dict[str, Comparison]:
    """Holm step-down over metrics; each interval is redone at the level its verdict used."""
    order = sorted(comparisons, key=lambda name: comparisons[name].p_value)
    total, adjusted, level, stopped = len(order), 0.0, alpha, False
    result = {}
    for rank, name in enumerate(order):
        item = comparisons[name]
        adjusted = max(adjusted, min(1.0, (total - rank) * item.p_value))
        if not stopped:
            level = alpha / (total - rank)
            stopped = adjusted >= alpha
        low, high, _, verdict = _infer(
            np.array(item.diffs), np.array(item.codes, dtype=int), item.method, level
        )
        result[name] = replace(
            item,
            low=low,
            high=high,
            verdict=verdict,
            confidence=1 - level,
            p_adjusted=adjusted,
        )
    return {name: result[name] for name in comparisons}

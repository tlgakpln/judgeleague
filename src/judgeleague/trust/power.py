"""Sample size planner: how many cases for a target interval width or difference."""

import math
from collections.abc import Callable
from functools import lru_cache
from statistics import NormalDist
from typing import cast

from judgeleague.trust.dist import binom_cdf, t_quantile
from judgeleague.trust.paired import Comparison
from judgeleague.trust.stats import score_bounds, summary_bounds

_EXACT_LIMIT = 5000  # above this the asymptotic McNemar size is used
_MAX_N = 10_000_000


def _smallest(enough: Callable[[int], bool], start: int = 2) -> int:
    """Smallest n >= start that is enough, for an (almost) monotone condition."""
    low, high = start - 1, start
    while not enough(high):
        low, high = high, high * 2
        if high > _MAX_N:
            raise ValueError(f"the target needs more than {_MAX_N} cases")
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if enough(mid) else (mid, high)
    return high


def n_for_half_width(
    half_width: float,
    mean: float = 0.5,
    std: float | None = None,
    ties: float = 0.0,
    alpha: float = 0.05,
) -> int:
    """Cases (or groups) so that one mean interval is about mean +/- half_width.

    std is the spread of per-case scores (None means pass/fail scores) and ties the share
    of cases at the most common score.
    """
    if not (half_width > 0 and 0 <= mean <= 1 and (std is None or std >= 0)):
        raise ValueError("need half_width > 0, mean in [0, 1] and std >= 0")

    def narrow(n: int) -> bool:
        if std is None:
            low, high = score_bounds(mean, n, t_quantile(alpha, n - 1))
        else:
            low, high = summary_bounds(mean, std**2 / n, n, alpha, ties)
        return (high - low) / 2 <= half_width

    return _smallest(narrow)


@lru_cache(maxsize=65536)
def _critical_count(k: int, alpha: float) -> int:
    """Largest minority count among k discordant pairs that McNemar still rejects (-1: none)."""
    c = max(-1, int((k - NormalDist().inv_cdf(1 - alpha / 2) * math.sqrt(k)) / 2))
    while c >= 0 and 2 * binom_cdf(c, k, 0.5) >= alpha:
        c -= 1
    while 2 * binom_cdf(c + 1, k, 0.5) < alpha:
        c += 1
    return c


def mcnemar_power(n: int, mde: float, discordance: float, alpha: float = 0.05) -> float:
    """Exact probability that McNemar rejects with n cases and a true difference of mde."""
    share = min(1.0, (discordance + mde) / (2 * discordance))  # gains among discordant pairs
    centre, spread = n * discordance, 8 * math.sqrt(n * discordance * (1 - discordance)) + 1
    total = 0.0
    for k in range(max(0, int(centre - spread)), min(n, int(centre + spread)) + 1):
        c = _critical_count(k, alpha)
        if c < 0 or (discordance >= 1 and k < n):
            continue
        log_weight = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        log_weight += k * math.log(discordance)
        if k < n:
            log_weight += (n - k) * math.log1p(-discordance)
        reject = binom_cdf(c, k, share) + 1 - binom_cdf(k - c - 1, k, share)
        total += math.exp(log_weight) * reject
    return total


def n_for_difference(
    mde: float,
    *,
    discordance: float | None = None,
    sd: float | None = None,
    ties: float = 0.0,
    largest: float = 1.0,
    power: float = 0.8,
    alpha: float = 0.05,
) -> int:
    """Cases (or groups) to detect a difference of mde in a paired comparison.

    Give discordance (share of cases whose pass/fail result differs) for single-run
    pass/fail data, else sd of the per-case differences, the share of ties and the largest
    absolute difference.
    """
    if not (0 < mde <= 1 and 0 < power < 1 and 0 < alpha < 1):
        raise ValueError("need 0 < mde <= 1 and power, alpha in (0, 1)")
    if (discordance is None) == (sd is None):
        raise ValueError("give exactly one of discordance or sd")
    z_power = NormalDist().inv_cdf(power)
    if discordance is not None:
        if not 0 <= discordance <= 1:
            raise ValueError("discordance must be in [0, 1]")
        rate = max(discordance, mde)  # a difference of mde needs that many cases to differ
        z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
        rough = (z_alpha * math.sqrt(rate) + z_power * math.sqrt(rate - mde**2)) ** 2 / mde**2
        if rough > _EXACT_LIMIT:
            return math.ceil(rough + 2 / mde)
        return _smallest(lambda n: mcnemar_power(n, mde, rate, alpha) >= power)
    sd = cast(float, sd)  # exactly one of the two was given
    if not (sd >= 0 and 0 <= ties <= 1):
        raise ValueError("need sd >= 0 and ties in [0, 1]")
    if not 0 < largest <= 1:
        raise ValueError("largest must be in (0, 1]")
    weight = min(1.0, 2 * ties)

    def detects(n: int) -> bool:
        pseudo = 2 * weight * (largest**2 + mde**2)
        padded = math.sqrt((sd**2 * (n - 1) + pseudo) / (n - 1 + 2 * weight) / n)
        return mde - t_quantile(alpha, n - 1) * padded >= z_power * sd / math.sqrt(n)

    # The sign-flip test cannot reject at all below this many differing cases.
    n = _smallest(detects, max(2, math.floor(math.log2(2 / alpha)) + 1))
    # Below 30 cases the skewness correction of the interval costs about two cases (simulated).
    return n + 2 if n < 30 else n


def required_n(comparison: Comparison, mde: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Cases needed to detect mde, given the spread observed in a comparison."""
    if comparison.method == "mcnemar":
        return n_for_difference(mde, discordance=comparison.discordance, power=power, alpha=alpha)
    return n_for_difference(
        mde,
        sd=comparison.sd_diff,
        ties=comparison.tie_fraction,
        largest=max((abs(d) for d in comparison.diffs), default=0.0) or 1.0,
        power=power,
        alpha=alpha,
    )

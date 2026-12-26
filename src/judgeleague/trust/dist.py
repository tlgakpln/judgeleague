"""Student t, beta and binomial functions, so that runtime needs no scipy."""

import math
from functools import lru_cache


def bisect(below, low: float, high: float, steps: int = 80) -> float:
    """Point of [low, high] where the monotone predicate turns from True to False."""
    for _ in range(steps):
        mid = (low + high) / 2
        low, high = (mid, high) if below(mid) else (low, mid)
    return (low + high) / 2


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularised incomplete beta function I_x(a, b), by continued fraction."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    if x > (a + 1) / (a + b + 2):
        return 1 - beta_cdf(1 - x, b, a)
    log_front = a * math.log(x) + b * math.log1p(-x)
    log_front += math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    c, d = 1.0, 1 / _nonzero(1 - (a + b) * x / (a + 1))
    result = d
    for i in range(1, 10_000):
        for num in (
            i * (b - i) * x / ((a + 2 * i - 1) * (a + 2 * i)),
            -(a + i) * (a + b + i) * x / ((a + 2 * i) * (a + 2 * i + 1)),
        ):
            d = 1 / _nonzero(1 + num * d)
            c = _nonzero(1 + num / c)
            result *= c * d
        if abs(c * d - 1) < 1e-15:
            break
    return math.exp(log_front) * result / a


def _nonzero(value: float) -> float:
    return value if abs(value) > 1e-300 else 1e-300


def t_pvalue(t: float, df: int) -> float:
    """Two-sided p-value of a Student t statistic."""
    return 0.0 if math.isinf(t) else beta_cdf(df / (df + t * t), df / 2, 0.5)


@lru_cache(maxsize=4096)
def t_quantile(alpha: float, df: int) -> float:
    """Critical value t with a two-sided p-value of alpha."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    return bisect(lambda t: t_pvalue(t, df) > alpha, 0.0, 1e7, 100)


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0 or k >= n:
        return float(k >= n)
    return beta_cdf(1 - p, n - k, k + 1)


def beta_upper(k: int, n: int, confidence: float) -> float:
    """Exact (Clopper-Pearson) one-sided upper bound of a rate with k events in n trials."""
    if k >= n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log1p(-confidence) / n)
    return bisect(lambda p: binom_cdf(k, n, p) > 1 - confidence, 0.0, 1.0)


def poisson_lower(k: int, alpha: float) -> float:
    """One-sided lower bound of a Poisson mean after observing k >= 1 events."""

    def too_low(rate: float) -> bool:
        return 1 - math.exp(-rate) * sum(rate**i / math.factorial(i) for i in range(k)) < alpha

    return bisect(too_low, 0.0, float(k))

"""Agreement of a judge with human labels: kappa with an interval, TPR and TNR."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from judgeleague.trust.dist import t_quantile
from judgeleague.trust.stats import Interval, cluster_codes, cluster_deviations, mean_interval

# Interval choice by simulation (judge/human joint tables, binary and 1-5, n = 10..100,
# 34 settings, 95% nominal). Plain asymptotic interval: worst coverage 5%..39% and zero
# width on perfect agreement. Chosen: hull of the asymptotic interval and the same one
# after adding PSEUDO observations spread over the table: worst coverage 93.6%.
PSEUDO = 2.5
_LABELS = {"binary": (0, 1), "ordinal": (1, 2, 3, 4, 5)}


@dataclass(frozen=True)
class Agreement:
    """Cohen's kappa (quadratic weights when ordinal); None means "not measurable"."""

    scale: str
    n: int
    n_units: int
    observed: float | None  # share of identical labels
    kappa: float | None
    low: float | None
    high: float | None
    tpr: Interval | None  # binary only: human pass that the judge passes
    tnr: Interval | None  # binary only: human fail that the judge fails
    confidence: float
    reason: str | None = None  # why kappa is not measurable


def _influence(table: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray]:
    """Kappa of a count table and the influence of one observation in each of its cells."""
    share = table / table.sum()
    judge, human = share.sum(1), share.sum(0)
    disagree = (share * weights).sum()
    chance = judge @ weights @ human
    marginal = (weights @ human)[:, None] + (judge @ weights)[None, :]
    slope = disagree / chance**2 * (marginal - 2 * chance)
    return float(1 - disagree / chance), slope - (weights - disagree) / chance


def _indices(labels: Sequence, scale: str, who: str) -> np.ndarray:
    allowed = _LABELS[scale]
    for i, label in enumerate(labels):
        if label not in allowed:
            raise ValueError(f"{who} label {i} must be one of {allowed} for {scale}, got {label!r}")
    return np.array([allowed.index(label) for label in labels], dtype=int)


def agreement(
    judge: Sequence[int],
    human: Sequence[int],
    scale: Literal["binary", "ordinal"] = "binary",
    groups: Sequence[str | None] | None = None,
    alpha: float = 0.05,
) -> Agreement:
    """Compare judge labels with human labels of the same cases, one label per case."""
    if len(judge) != len(human):
        raise ValueError(f"{len(judge)} judge labels for {len(human)} human labels")
    x, y = _indices(judge, scale, "judge"), _indices(human, scale, "human")
    n = len(x)
    codes = cluster_codes(groups, n)
    units = int(codes.max()) + 1 if n else 0
    observed = float(np.mean(x == y)) if n else None

    def rate(label: int) -> Interval | None:
        where = np.flatnonzero(y == label)
        if scale != "binary" or not where.size:
            return None
        chosen = None if groups is None else [groups[int(i)] for i in where]
        return mean_interval([[float(x[i] == label)] for i in where], chosen, alpha)

    tpr, tnr = rate(1), rate(0)

    def result(kappa=None, low=None, high=None, reason=None):
        return Agreement(scale, n, units, observed, kappa, low, high, tpr, tnr, 1 - alpha, reason)

    if units < 2:
        return result(reason="fewer than 2 independent labelled cases")
    if len(np.unique(y)) < 2:
        return result(reason="all human labels are the same; label cases of both kinds")

    size = len(_LABELS[scale])
    steps = np.arange(size)
    weights = ((steps[:, None] - steps[None, :]) / (size - 1)) ** 2
    table = np.zeros((size, size))
    np.add.at(table, (x, y), 1)

    kappa, psi = _influence(table, weights)
    deviations = cluster_deviations(psi[x, y], codes)
    se = np.sqrt((deviations**2).sum() / (units * (units - 1)))
    smooth = table + PSEUDO / size**2
    smoothed, smooth_psi = _influence(smooth, weights)
    share = smooth / smooth.sum()
    smooth_se = np.sqrt((share * (smooth_psi - (share * smooth_psi).sum()) ** 2).sum() / units)
    q = t_quantile(alpha, units - 1)
    low = max(-1.0, min(kappa - q * se, smoothed - q * smooth_se))
    high = min(1.0, max(kappa + q * se, smoothed + q * smooth_se))
    return result(kappa, float(low), float(high))

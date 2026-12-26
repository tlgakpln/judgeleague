"""Correct a judge's mean score with human labels on a random subset of the cases."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from judgeleague.trust.dist import t_quantile
from judgeleague.trust.stats import cluster_codes, cluster_deviations, summary_bounds, tie_fraction

# Estimator: mean judge score over all cases plus mean of (label - judge) over the labelled
# ones (prediction-powered / difference estimator, PPI++ with the judge's weight tuned).
# Interval: score interval for the sampling of the cases, combined with a t interval for the
# labelling error, padded with pseudo disagreements in both directions while residuals tie.
# Simulated, binary labels, 95% nominal (n = 50..1000 cases, 20..100 labels, rate 0.5..0.95):
#   plain difference estimator: worst coverage 64%, near-zero width when judge and labels agree
#   Rogan-Gladen:               covers, but 50% wider than using the labels alone
#   chosen:                     worst 94.5%, on average 13% narrower than the labels alone
#   chosen, 1-5 labels:         worst 96%; cases sharing a group: worst 95.7%
#   Known dips: a rate of 0.05 or below (or 0.98 or above) with a very one-sided judge: 91.5%.
MIN_LABELS = 20
PSEUDO = 0.5  # weight of each of the two pseudo disagreements, 1 while none was seen


@dataclass(frozen=True)
class Correction:
    """A corrected mean and its interval; all None, with a reason, when not computed."""

    mean: float | None
    low: float | None
    high: float | None
    n_labels: int  # labelled cases used
    n_cases: int  # cases with a judge score
    judge_weight: float | None  # 0: the labels alone; 1: the plain difference estimator
    method: str | None  # "ppi++", "ppi" or "labels" (every case is labelled)
    confidence: float
    reason: str | None = None


def corrected_bounds(
    judge_all: np.ndarray,
    judge: np.ndarray,
    human: np.ndarray,
    alpha: float = 0.05,
    tune: bool = True,
    codes_all: np.ndarray | None = None,
    codes: np.ndarray | None = None,
):
    """(mean, low, high, judge weight) over the last axis; codes (1-D only) name clusters.

    judge_all has one judge score per case; judge and human one value per labelled case.
    """
    total, n = judge_all.shape[-1], human.shape[-1]
    mean_judge, mean_human = judge.mean(-1), human.mean(-1)
    spread = ((judge - mean_judge[..., None]) ** 2).sum(-1)
    covariance = ((judge - mean_judge[..., None]) * (human - mean_human[..., None])).sum(-1)
    if n == total:
        weight = np.zeros_like(mean_human)
    elif tune:
        ratio = covariance / np.where(spread > 1e-12, spread, 1.0)
        weight = np.where(spread > 1e-12, np.clip(ratio, 0, 1), 1.0)
    else:
        weight = np.ones_like(mean_human)
    residual = human - weight[..., None] * judge
    mean_residual = residual.mean(-1)
    theta = np.clip(weight * judge_all.mean(-1) + mean_residual, 0, 1)

    if codes is None:
        deviations = residual - mean_residual[..., None]
    else:
        deviations = cluster_deviations(residual, codes)
    units = deviations.shape[-1]
    # Not one disagreement says little about rare ones: then the padding counts double.
    silent = np.all(np.abs(judge - human) < 1e-9, axis=-1)
    pad = PSEUDO * (1 + silent) * np.minimum(1, 2 * tie_fraction(deviations))
    squares = (deviations**2).sum(-1) + 2 * pad * (1 + mean_residual**2)
    variance = squares / ((units - 1 + 2 * pad) * units)
    labelling = t_quantile(alpha, units - 1) ** 2 * max(0.0, 1 - n / total) * variance

    size = float(total)  # cases that are worth an independent one
    if codes_all is not None:
        groups = int(codes_all.max()) + 1
        plain = judge_all.var(ddof=1) / total
        if plain > 1e-12:
            clustered = (cluster_deviations(judge_all, codes_all) ** 2).sum()
            size = total / max(1.0, clustered / (groups * (groups - 1)) / plain)
        else:
            size = float(groups)
    size = max(2, round(size))
    if np.all((human == 0) | (human == 1)):
        case_variance: float | np.ndarray = theta * (1 - theta)
        ties: float | np.ndarray = 0.0
    else:
        case_variance, ties = human.var(-1, ddof=1), tie_fraction(human)
    low, high = summary_bounds(theta, case_variance / size, size, alpha, ties)
    low = theta - np.sqrt((theta - low) ** 2 + labelling)
    high = theta + np.sqrt((high - theta) ** 2 + labelling)
    return theta, np.clip(low, 0, 1), np.clip(high, 0, 1), weight


def corrected_mean(
    scores: Mapping[str, float],
    labelled: Mapping[str, tuple[float, float]],
    groups: Mapping[str, str | None] | None = None,
    alpha: float = 0.05,
    tune: bool = True,
) -> Correction:
    """Corrected mean of `scores` (case id: judge score) from {case id: (judge, human)}.

    All values are in [0, 1]. The interval is only valid if the labelled cases are a random
    sample of the cases.
    """
    if unknown := sorted(set(labelled) - set(scores)):
        raise ValueError(f"labelled cases without a judge score: {unknown}")
    ids = sorted(scores)
    chosen = [i for i in ids if i in labelled]
    judge_all = np.array([scores[i] for i in ids], dtype=float)
    pairs = np.array([labelled[i] for i in chosen], dtype=float).reshape(-1, 2)
    for values in (judge_all, pairs):
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError("scores and labels must be finite numbers in [0, 1]")

    def missing(reason: str) -> Correction:
        return Correction(None, None, None, len(chosen), len(ids), None, None, 1 - alpha, reason)

    if len(chosen) < MIN_LABELS:
        return missing(f"{len(chosen)} labelled case(s) with a score; at least {MIN_LABELS} needed")
    codes_all = codes = None
    if groups is not None and any(groups.get(i) is not None for i in ids):
        codes_all = cluster_codes([groups.get(i) for i in ids], len(ids))
        codes = cluster_codes([groups.get(i) for i in chosen], len(chosen))
        if codes.max() < 1 or codes_all.max() < 1:
            return missing("the labelled cases form a single group")
    mean, low, high, weight = corrected_bounds(
        judge_all, pairs[:, 0], pairs[:, 1], alpha, tune, codes_all, codes
    )
    mean = float(mean)
    method = "labels" if len(chosen) == len(ids) else "ppi++" if tune else "ppi"
    low, high = min(float(low), mean), max(float(high), mean)
    return Correction(
        mean, low, high, len(chosen), len(ids), float(weight), method, confidence=1 - alpha
    )

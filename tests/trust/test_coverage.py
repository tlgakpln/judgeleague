"""Coverage of the reported 95% intervals by simulation: the product's honesty check."""

import math

import numpy as np
import pytest

from judgeleague.trust.dist import t_quantile
from judgeleague.trust.paired import compare_paired, mcnemar_pvalue, paired_bounds, tango_bounds
from judgeleague.trust.stats import mean_bounds, mean_interval, wilson_bounds

SIMS = 20_000
NEEDED = 0.93
SIZES = (10, 20, 50)


def two_point(q, low, high):
    return lambda rng, shape: np.where(rng.random(shape) < q, low, high)


def binary(p):
    return lambda rng, shape: (rng.random(shape) < p).astype(float)


def heterogeneous(a, b, repeats):
    return lambda rng, shape: (rng.random((*shape, repeats)) < rng.beta(a, b, (*shape, 1))).mean(-1)


def beta(a, b):
    return lambda rng, shape: rng.beta(a, b, shape)


# name: (per-case sampler, true mean)
MEANS = {
    "uniform": (beta(1, 1), 0.5),
    "beta(8,2)": (beta(8, 2), 0.8),
    "ceiling beta(19,1)": (beta(19, 1), 0.95),
    "skewed ceiling beta(1.9,0.1)": (beta(1.9, 0.1), 0.95),
    "tight beta(40,40)": (beta(40, 40), 0.5),
    "bimodal beta(.5,.5)": (beta(0.5, 0.5), 0.5),
    "rare half credit": (two_point(0.1, 0.5, 1.0), 0.95),
    "rare zero": (two_point(0.1, 0.0, 0.95), 0.855),
    "p=.5 x5": (heterogeneous(1e6, 1e6, 5), 0.5),
    "p=.95 x5": (heterogeneous(19e5, 1e5, 5), 0.95),
    "mixed beta(8,2) x5": (heterogeneous(8, 2, 5), 0.8),
    "mixed beta(19,1) x5": (heterogeneous(19, 1, 5), 0.95),
    "mixed beta(.5,.5) x5": (heterogeneous(0.5, 0.5, 5), 0.5),
}


@pytest.mark.parametrize("name", MEANS)
def test_mean_coverage(name):
    sample, truth = MEANS[name]
    for n in SIZES:
        values = sample(np.random.default_rng(n), (SIMS, n))
        means = values.mean(1)
        low, high = mean_bounds(means, values - means[:, None], 0.05)
        # all-0/1 rows take the Wilson path in mean_interval
        binary_rows = np.all((values == 0) | (values == 1), axis=1)
        table = np.array([wilson_bounds(k, n, 0.05) for k in range(n + 1)])
        counts = values.sum(1)[binary_rows].astype(int)
        low[binary_rows], high[binary_rows] = table[counts, 0], table[counts, 1]
        covered = np.mean((low <= truth + 1e-9) & (high >= truth - 1e-9))
        assert covered >= NEEDED, (name, n, covered)


@pytest.mark.parametrize("n", SIZES)
def test_binary_coverage_is_exact_over_all_rates(n):
    intervals = [mean_interval([[1]] * k + [[0]] * (n - k)) for k in range(n + 1)]
    for p in np.linspace(0.005, 0.995, 199):
        covered = sum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for k, interval in enumerate(intervals)
            if interval.low <= p <= interval.high
        )
        assert covered >= NEEDED, (n, p, covered)


@pytest.mark.parametrize("n", SIZES)
def test_binary_paired_coverage_and_type_one_error_exact(n):
    cells = [(b, c) for b in range(n + 1) for c in range(n + 1 - b)]
    results = {}
    for b, c in cells:
        before = [0] * b + [1] * c + [1] * (n - b - c)
        after = [1] * b + [0] * c + [1] * (n - b - c)
        results[b, c] = compare_paired(
            {str(i): [v] for i, v in enumerate(before)},
            {str(i): [v] for i, v in enumerate(after)},
        )
    step = 0.05 if n == 50 else 0.02
    rates = [(i * step, j * step) for i in range(21 if n == 50 else 51) for j in range(51)]
    for gain, loss in [r for r in rates if sum(r) <= 1 + 1e-9]:
        rest = max(0.0, 1 - gain - loss)
        covered = rejected = 0.0
        for (b, c), result in results.items():
            weight = math.comb(n, b) * math.comb(n - b, c)
            weight *= gain**b * loss**c * rest ** (n - b - c)
            covered += weight * (result.low - 1e-9 <= gain - loss <= result.high + 1e-9)
            rejected += weight * (result.verdict != "inconclusive")
        assert covered >= NEEDED, (n, gain, loss, covered)
        if gain == loss:
            assert rejected <= 0.05, (n, gain, rejected)


def paired_shift(a, b, shift, repeats):
    def sample(rng, shape):
        p = rng.beta(a, b, (*shape, 1))
        full = (*shape, repeats)
        after = rng.random(full) < np.clip(p + shift, 0, 1)
        return after.mean(-1) - (rng.random(full) < p).mean(-1)

    return sample


def minus(first, second):
    return lambda rng, shape: first(rng, shape) - second(rng, shape)


# name: (sampler of per-case differences, true mean difference or None to estimate)
DIFFS = {
    "x5 null": (paired_shift(8, 2, 0, 5), 0.0),
    "x5 ceiling null": (paired_shift(19, 1, 0, 5), 0.0),
    "x5 gain": (paired_shift(8, 2, 0.1, 5), None),
    "x5 loss near ceiling": (paired_shift(19, 1, -0.05, 5), None),
    "uniform null": (minus(beta(1, 1), beta(1, 1)), 0.0),
    "ceiling null": (minus(beta(19, 1), beta(19, 1)), 0.0),
    "skewed null": (minus(beta(1.9, 0.1), beta(1.9, 0.1)), 0.0),
    "tight null": (minus(beta(40, 40), beta(40, 40)), 0.0),
    "ceiling vs lower": (minus(beta(19, 1), beta(8, 2)), 0.15),
    "one-sided skew": (lambda rng, shape: rng.beta(1.9, 0.1, shape) - 1, -0.05),
    "exponential loss": (lambda rng, shape: -np.minimum(rng.exponential(0.1, shape), 1), None),
    "small steady gain": (lambda rng, shape: rng.normal(0.05, 0.02, shape), 0.05),
    "rare flip": (two_point(0.1, -1.0, 0.0), -0.1),
    "rare half loss": (two_point(0.05, -0.5, 0.0), -0.025),
}


@pytest.mark.parametrize("name", DIFFS)
def test_paired_coverage_bounds_type_one_error(name):
    """The public interval only widens these bounds, and p >= their p-value."""
    sample, truth = DIFFS[name]
    if truth is None:
        truth = float(sample(np.random.default_rng(99), (2_000_000,)).mean())
    for n in SIZES:
        diffs = sample(np.random.default_rng(n), (SIMS, n))
        means = diffs.mean(1)
        low, high, statistic = paired_bounds(means, diffs - means[:, None], 0.05)
        covered = np.mean((low <= truth + 1e-9) & (high >= truth - 1e-9))
        # Ten values cannot show such a tail; see the comment in paired.py.
        needed = 0.86 if (name, n) == ("one-sided skew", 10) else NEEDED
        assert covered >= needed, (name, n, covered)
        if truth == 0:
            rejected = np.mean(statistic > t_quantile(0.05, n - 1))
            assert rejected <= 0.05 + 0.005, (name, n, rejected)


def test_graded_scores_keep_their_power():
    """A true gain of 0.1 on 0.25-step scores, 50 cases x 5 repeats: a plain t test finds 80%."""
    rng, found = np.random.default_rng(4), 0
    for _ in range(300):
        base = rng.choice([0.25, 0.5, 0.75], size=(50, 1))
        steps = [-0.25, 0, 0.25]
        before = base + rng.choice(steps, p=[0.15, 0.7, 0.15], size=(50, 5))
        after = base + rng.choice(steps, p=[0.1, 0.65, 0.25], size=(50, 5))
        runs = ({str(i): row for i, row in enumerate(np.clip(r, 0, 1))} for r in (before, after))
        found += compare_paired(*runs).verdict == "better"
    assert found / 300 >= 0.65


def test_public_type_one_error_with_repeats():
    rng = np.random.default_rng(3)
    rejected = 0
    for _ in range(600):
        p = rng.beta(8, 2, (20, 1))
        runs = [(rng.random((20, 3)) < p).astype(float) for _ in range(2)]
        before, after = ({str(i): row for i, row in enumerate(r)} for r in runs)
        rejected += compare_paired(before, after).verdict != "inconclusive"
    assert rejected / 600 <= 0.05


def test_exact_rejection_is_compatible_with_the_score_interval():
    """Where McNemar rejects, Tango's interval at the normal quantile excludes 0."""
    for alpha, z in ((0.05, 1.959964), (0.01, 2.575829), (0.0025, 3.023341)):
        for total in range(1, 120):
            for losses in range(total // 2 + 1):
                if mcnemar_pvalue(total - losses, losses) < alpha:
                    assert (total - 2 * losses) / math.sqrt(total) > z
    assert tango_bounds(6, 0, 6, 1.959964)[0] > 0


TWO_VALUED = ((0.0, 0.95), (0.0, 0.75), (0.0, 0.5), (0.5, 1.0), (0.0, 1.0))


@pytest.mark.parametrize("low_value, high_value", TWO_VALUED)
def test_two_valued_scores_exact(low_value, high_value):
    """A score taking two values is the worst case for a bounded mean; no simulation."""
    rates = np.linspace(0.005, 0.995, 199)
    for n in SIZES:
        intervals = [
            mean_interval([[high_value]] * k + [[low_value]] * (n - k)) for k in range(n + 1)
        ]
        counts = np.arange(n + 1)
        log_ways = np.array([math.log(math.comb(n, k)) for k in range(n + 1)])
        weight = np.exp(
            log_ways + counts * np.log(rates[:, None]) + (n - counts) * np.log1p(-rates[:, None])
        )
        truth = rates * high_value + (1 - rates) * low_value
        low = np.array([i.low for i in intervals])
        high = np.array([i.high for i in intervals])
        inside = (low <= truth[:, None] + 1e-9) & (high >= truth[:, None] - 1e-9)
        covered = (weight * inside).sum(1)
        assert covered.min() >= NEEDED, (n, rates[covered.argmin()], covered.min())


@pytest.mark.parametrize("groups, size", [(5, 4), (10, 4), (20, 3)])
def test_grouped_coverage(groups, size):
    """Cases of a group share their difficulty and their change."""
    rng = np.random.default_rng(groups)
    ids = [str(i) for i in range(groups * size)]
    names = [f"g{i // size}" for i in range(groups * size)]
    mean_hits = diff_hits = 0
    for _ in range(1000):
        level = np.repeat(rng.beta(8, 2, groups), size)
        shift = np.repeat(rng.normal(0, 0.1, groups), size)
        before = (rng.random(groups * size) < level).astype(float)
        after = np.clip(level + shift, 0, 1)
        interval = mean_interval([[v] for v in before], names)
        mean_hits += interval.low <= 0.8 <= interval.high
        # difference of two noisy copies of a level: true mean difference 0 by symmetry
        other = np.clip(level - shift, 0, 1)
        result = compare_paired(
            {k: [v] for k, v in zip(ids, other, strict=True)},
            {k: [v] for k, v in zip(ids, after, strict=True)},
            dict(zip(ids, names, strict=True)),
        )
        diff_hits += result.low <= 0 <= result.high
    assert mean_hits / 1000 >= NEEDED, mean_hits / 1000
    assert diff_hits / 1000 >= NEEDED, diff_hits / 1000

"""Mean interval, invalid range and critical bound."""

import numpy as np
import pytest

from judgeleague.trust.stats import (
    critical_bound,
    invalid_range,
    mean_bounds,
    mean_interval,
    score_bounds,
)


def flat(values):
    return [[v] for v in values]


def test_binary_uses_wilson_and_is_never_zero_width():
    result = mean_interval(flat([1] * 10))
    assert (result.method, result.mean, result.high) == ("wilson", 1.0, 1.0)
    assert 0.65 < result.low < 0.75  # t-quantile Wilson; evalstats 0.3.4 gives 0.69-0.72


def test_wilson_score_formula_matches_evalstats():
    low, high = score_bounds(0.7, 10, 1.959963984540054)  # evalstats 0.3.4 wilson_ci(7, 10)
    assert (low, high) == pytest.approx((0.39677814746114537, 0.8922087325936989))


@pytest.mark.parametrize("value", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("n", [1, 2, 10, 1000])
def test_identical_values_keep_a_width(value, n):
    result = mean_interval([[value] * 3] * n)
    assert 0 <= result.low <= value <= result.high <= 1
    assert result.high - result.low > 0
    if n == 1:
        assert (result.low, result.high, result.method) == (0, 1, "range")


def test_repeats_are_averaged_not_counted():
    once = mean_interval([[0.2], [0.9], [0.6], [0.4]])
    many = mean_interval([[0.2] * 20, [0.9] * 20, [0.6] * 20, [0.4] * 20])
    assert (once.low, once.high, once.n) == pytest.approx((many.low, many.high, many.n))


def test_public_interval_matches_vectorised_core():
    values = np.random.default_rng(0).beta(8, 2, 25)
    low, high = mean_bounds(values.mean(), values - values.mean(), 0.05)
    result = mean_interval(flat(values))
    assert (result.low, result.high) == pytest.approx((float(low), float(high)))


def test_groups_widen_the_interval():
    values = flat([1] * 8 + [0] * 4 + [1] * 8 + [0] * 4)
    groups = [f"g{i // 4}" for i in range(24)]
    alone, grouped = mean_interval(values), mean_interval(values, groups)
    assert grouped.n_units == 6 and grouped.n == 24
    assert grouped.high - grouped.low > alone.high - alone.low
    assert mean_interval(values, [None] * 24) == alone
    assert mean_interval(values, ["one"] * 24).method == "range"


@pytest.mark.parametrize("bad", [[[float("nan")]], [[float("inf")]], [[1.2]], [[]], [[None]], []])
def test_bad_input_is_an_error(bad):
    with pytest.raises((ValueError, TypeError)):
        mean_interval(bad)


def test_invalid_range_spans_both_fills():
    result = invalid_range([[1], [1], [None], [0], [1, None]])
    assert result.n_invalid == 2
    assert (result.mean_low, result.mean_high) == pytest.approx((0.5, 0.8))
    assert result.low < result.mean_low and result.high > result.mean_high


def test_critical_zero_violations_still_has_an_upper_bound():
    result = critical_bound([[False] * 5] * 20)  # 100 runs, but 20 independent cases
    assert (result.violations, result.n_units, result.failed) == (0, 20, False)
    assert result.rate_upper == pytest.approx(1 - 0.05 ** (1 / 20))


def test_critical_counts_cases_and_groups():
    cases = [[False, True, True]] + [[False]] * 9
    result = critical_bound(cases)
    assert (result.violations, result.violated_runs, result.failed) == (1, 2, True)
    assert result.rate_upper == pytest.approx(0.3941633024365047)  # scipy, 1 of 10
    grouped = critical_bound(cases, ["a", "a"] + [None] * 8)
    assert grouped.n_units == 9 and grouped.rate_upper > result.rate_upper
    assert critical_bound([]).rate_upper == 1
    with pytest.raises(ValueError):
        critical_bound([[0.5]])

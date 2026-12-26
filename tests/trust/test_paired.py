"""Paired comparison and Holm correction."""

import numpy as np
import pytest

from judgeleague.trust.paired import (
    compare_paired,
    holm,
    mcnemar_pvalue,
    sign_flip_pvalue,
    tango_bounds,
)

Z = 1.959963984540054


def runs(values):
    return {f"c{i:03}": list(np.atleast_1d(v)) for i, v in enumerate(values)}


def consistent(result):
    """The verdict, the interval and the p-value must say the same thing."""
    alpha = 1 - result.confidence
    expected = "inconclusive"
    if result.low > 0:
        expected = "better"
    elif result.high < 0:
        expected = "worse"
    assert result.verdict == expected, result
    assert (result.p_value < alpha - 1e-12) <= (expected != "inconclusive"), result
    assert -1 <= result.low <= result.difference <= result.high <= 1
    assert result.high > result.low


def test_reference_values():
    # scipy 1.18.1 binomtest; evalstats 0.3.4 tango_scc_paired_ci(c=0); scipy permutation_test
    for (b, c), p in (((5, 0), 0.0625), ((12, 3), 0.03515625), ((40, 25), 0.08168153394154003)):
        assert mcnemar_pvalue(b, c) == pytest.approx(p)
    assert tango_bounds(12, 3, 50, Z) == pytest.approx((0.03138625782541577, 0.32988776706227624))
    assert tango_bounds(0, 0, 10, Z) == pytest.approx((-0.2775327998628892, 0.2775327998628892))
    assert tango_bounds(6, 0, 6, Z) == pytest.approx((0.21933142419566917, 1.0))
    d = np.array([0.2, 0.1, -0.05, 0.3, 0, 0.15, 0.25, -0.1, 0.2, 0.05])
    assert sign_flip_pvalue(d) == pytest.approx(0.04296875)


def test_binary_single_runs_use_exact_mcnemar():
    result = compare_paired(
        runs([0] * 12 + [1] * 3 + [1] * 35), runs([1] * 12 + [0] * 3 + [1] * 35)
    )
    assert (result.method, result.improved, result.worsened) == ("mcnemar", 12, 3)
    assert result.p_value == pytest.approx(0.03515625)
    assert result.verdict == "better" and result.difference == pytest.approx(0.18)
    consistent(result)


def test_missing_cases_are_reported_on_both_sides():
    result = compare_paired({"a": [1], "b": [0], "x": [1]}, {"a": [1], "b": [1], "y": [0]})
    assert (result.only_baseline, result.only_candidate, result.n) == (("x",), ("y",), 2)
    empty = compare_paired({"a": [1]}, {"b": [1]})
    assert (empty.n, empty.low, empty.high, empty.verdict) == (0, -1, 1, "inconclusive")


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_identical_runs_are_inconclusive_with_a_width(value):
    same = runs([value] * 15)
    result = compare_paired(same, same)
    assert (result.verdict, result.p_value, result.difference) == ("inconclusive", 1.0, 0.0)
    consistent(result)


def test_clear_continuous_regression():
    before = np.random.default_rng(1).uniform(0.6, 0.9, 40)
    after = before - np.random.default_rng(2).uniform(0.05, 0.15, 40)
    result = compare_paired(runs(before), runs(after))
    assert (result.method, result.verdict, result.worsened) == ("paired", "worse", 40)
    assert result.tie_fraction == 0 and result.high - result.low < 0.03
    consistent(result)


def test_groups_are_the_unit():
    before, after = runs([0] * 20), runs([1] * 10 + [0] * 10)
    groups = {key: f"g{i // 10}" for i, key in enumerate(before)}
    assert compare_paired(before, after).verdict == "better"
    grouped = compare_paired(before, after, groups)
    assert (grouped.verdict, grouped.n_units, grouped.method) == ("inconclusive", 2, "paired")
    consistent(grouped)


@pytest.mark.parametrize("seed", range(3))
def test_verdict_never_contradicts_interval(seed):
    rng = np.random.default_rng(seed)
    for _ in range(150):
        n, repeats = int(rng.integers(2, 40)), int(rng.choice([1, 1, 3]))
        p = rng.uniform(0, 1, n)
        shift = rng.uniform(-0.6, 0.6)
        if rng.random() < 0.6:
            before = rng.binomial(1, p[:, None], (n, repeats))
            after = rng.binomial(1, np.clip(p + shift, 0, 1)[:, None], (n, repeats))
        else:
            before = p[:, None] * np.ones(repeats)
            after = np.clip(before + shift + rng.normal(0, rng.choice([0, 0.1]), (n, 1)), 0, 1)
        result = compare_paired(runs(before), runs(after), alpha=float(rng.choice([0.05, 0.005])))
        consistent(result)


def test_holm_adjusts_verdicts_and_intervals():
    zeros, ones = runs([0] * 30), {k: [1] for k in runs([0] * 30)}
    weak = runs([1] * 7 + [0] * 23)  # 7 gains, 0 losses: p = 0.0156
    results = {
        "strong": compare_paired(zeros, ones),
        "weak": compare_paired(zeros, weak),
        "none_a": compare_paired(zeros, zeros),
        "none_b": compare_paired(zeros, zeros),
    }
    assert results["weak"].verdict == "better"
    adjusted = holm(results)
    assert list(adjusted) == list(results)
    # statsmodels 0.15 multipletests(method="holm") rule: sorted p times 4, 3, 2, 1
    assert adjusted["weak"].p_adjusted == pytest.approx(3 * 0.015625)
    assert adjusted["weak"].verdict == "better"
    assert adjusted["weak"].low < results["weak"].low
    for result in adjusted.values():
        consistent(result)
    six = holm(results | {f"x{i}": compare_paired(zeros, zeros) for i in range(4)})
    assert six["weak"].verdict == "inconclusive" and six["strong"].verdict == "better"
    for result in six.values():
        consistent(result)


def test_ten_small_gains_and_no_loss_are_an_improvement():
    before = {str(i): [0.5] for i in range(50)}
    after = {str(i): [0.75 if i < 10 else 0.5] for i in range(50)}
    result = compare_paired(before, after)
    assert (result.verdict, result.improved, result.worsened) == ("better", 10, 0)

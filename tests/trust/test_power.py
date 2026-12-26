"""Sample size planner, checked against the statistics it plans for."""

import numpy as np
import pytest

from judgeleague.trust.paired import compare_paired, mcnemar_pvalue
from judgeleague.trust.power import mcnemar_power, n_for_difference, n_for_half_width, required_n
from judgeleague.trust.stats import mean_interval


def test_half_width_matches_the_reported_interval():
    n = n_for_half_width(0.05)
    assert 370 <= n <= 400
    result = mean_interval([[i % 2] for i in range(n + n % 2)])
    assert (result.high - result.low) / 2 == pytest.approx(0.05, abs=0.001)
    values = np.random.default_rng(0).normal(0.7, 0.2, 4000).clip(0, 1)
    n = n_for_half_width(0.05, float(values.mean()), float(values.std(ddof=1)))
    widths = [mean_interval([[v] for v in values[i : i + n]]) for i in range(0, 3000, n)]
    assert np.mean([(w.high - w.low) / 2 for w in widths]) == pytest.approx(0.05, rel=0.08)


def test_mcnemar_power_is_exact():
    assert mcnemar_power(128, 0.1, 0.2) == pytest.approx(0.6657688667514845)  # scipy 1.18.1
    n = n_for_difference(0.1, discordance=0.2)
    assert mcnemar_power(n, 0.1, 0.2) >= 0.8 > mcnemar_power(n - 8, 0.1, 0.2)


@pytest.mark.parametrize("mde, discordance", [(0.1, 0.2), (0.2, 0.3)])
def test_planned_binary_n_gives_the_power(mde, discordance):
    n = n_for_difference(mde, discordance=discordance)
    rng = np.random.default_rng(5)
    gain, loss = (discordance + mde) / 2, (discordance - mde) / 2
    counts = rng.multinomial(n, [gain, loss, 1 - discordance], 4000)
    power = np.mean([mcnemar_pvalue(int(b), int(c)) < 0.05 for b, c, _ in counts])
    assert 0.78 <= power <= 0.86


@pytest.mark.parametrize("mde, sd", [(0.05, 0.1), (0.1, 0.3), (0.1, 0.1), (0.15, 0.1)])
def test_planned_continuous_n_gives_the_power(mde, sd):
    n = n_for_difference(mde, sd=sd)
    rng = np.random.default_rng(6)
    wins = 0
    for _ in range(600):
        before = dict(enumerate_ids(np.full(n, 0.5)))
        after = dict(enumerate_ids(0.5 + rng.normal(mde, sd, n).clip(-0.5, 0.5)))
        wins += compare_paired(before, after).verdict == "better"
    assert 0.75 <= wins / 600 <= 0.9


def enumerate_ids(values):
    return ((str(i), [float(v)]) for i, v in enumerate(values))


def test_required_n_follows_the_comparison():
    before = dict(enumerate_ids([0] * 20 + [1] * 80))
    after = dict(enumerate_ids([1] * 20 + [1] * 80))
    result = compare_paired(before, after)
    assert required_n(result, 0.1) == n_for_difference(0.1, discordance=0.2)
    assert n_for_difference(0.05, sd=0.2) > n_for_difference(0.1, sd=0.2)
    assert n_for_difference(0.1, sd=0.2, ties=0.5) > n_for_difference(0.1, sd=0.2)
    assert n_for_difference(0.5, sd=0.0) == 8  # 6 for the sign-flip test, plus 2
    assert n_for_difference(0.01, discordance=0.3) > 20_000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mde": 0.1},
        {"mde": 0.1, "sd": 1, "discordance": 0.2},
        {"mde": 0, "sd": 0.1},
        {"mde": float("nan"), "sd": 0.1},
        {"mde": 0.1, "discordance": 1.5},
    ],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        n_for_difference(**kwargs)
    with pytest.raises(ValueError):
        n_for_half_width(0)

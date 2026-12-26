"""Tests for @metric."""

import asyncio

import numpy as np
import pytest

from judgeleague import MetricResult, Sample, TestCase, create_metric, metric
from judgeleague.metrics import base


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    monkeypatch.setattr("judgeleague.metrics.function._REGISTRY", base._REGISTRY)


def _score(checked):
    sample = Sample(test_case_id="c", output="hi")
    result = asyncio.run(checked.score(TestCase(id="c", input="q"), sample))
    return result.value if result.status == "ok" else result.reason


@pytest.mark.parametrize(
    ("returned", "expected"),
    [(True, 1), (False, 0), (0.25, 0.25), (np.bool_(True), 1), (np.float32(0.5), 0.5),
     (MetricResult(value=0.5, reason="half"), 0.5)],
)  # fmt: skip
def test_accepted_results(returned, expected):
    @metric
    def plain(case, sample):
        return returned

    @metric(name="other")
    async def coroutine(case, sample):
        return returned

    assert (_score(plain), _score(coroutine)) == (expected, expected)
    assert (plain.name, coroutine.name) == ("plain", "other")


@pytest.mark.parametrize("returned", [None, float("nan"), 1.5, -1, "yes"])
def test_other_results_are_invalid(returned):
    @metric
    def plain(case, sample):
        return returned

    assert repr(returned) in _score(plain)


def test_registered_described_and_callable():
    @metric
    def short(case, sample):
        """Short answers only."""
        return len(sample.output) < 3

    assert short.describe() == {"kind": "short", "name": "short"}
    assert _score(create_metric(**short.describe())) == 1
    assert short(None, Sample(test_case_id="c", output="long")) is False
    assert short.__doc__ == "Short answers only."


def test_same_function_can_be_defined_again_but_names_do_not_clash():
    def define():
        @metric
        def again(case, sample):
            return True

        return again

    define()
    assert _score(define()) == 1
    with pytest.raises(ValueError, match="already registered"):
        metric(name="exact")(lambda case, sample: True)

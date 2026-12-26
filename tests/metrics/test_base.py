"""Tests for the metric registry and the shared base class."""

import asyncio
import json

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics import available_metrics, create_metric, register
from judgeleague.metrics.base import BaseMetric

_OPTIONS = {
    "exact": {},
    "contains": {},
    "regex": {"pattern": "a"},
    "json_schema": {"schema": {}},
}


def test_builtin_kinds_and_names():
    assert set(_OPTIONS) <= set(available_metrics())
    for kind, options in _OPTIONS.items():
        metric = create_metric(kind, **options)
        assert (metric.name, metric.version, metric.judge_id) == (kind, "1", None)
        assert create_metric(kind, name="mine", **options).name == "mine"


@pytest.mark.parametrize("kind", _OPTIONS)
def test_failed_app_call_is_invalid_for_every_metric(kind):
    case = TestCase(id="c", input="q", expected="a")
    sample = Sample(test_case_id="c", error="timeout \ud800")
    result = asyncio.run(create_metric(kind, **_OPTIONS[kind]).score(case, sample))
    assert (result.status, result.value) == ("invalid", None)
    assert "timeout" in result.reason


def test_unknown_kind_lists_known_ones():
    with pytest.raises(ValueError, match="unknown metric 'nope'.*contains, .*correctness, exact"):
        create_metric("nope")


@pytest.mark.parametrize(("kind", "options"), [("exact", {"typo": 1}), ("regex", {})])
def test_bad_options_name_the_metric(kind, options):
    with pytest.raises(ValueError, match=f"metric '{kind}'"):
        create_metric(kind, **options)


def test_duplicate_registration():
    with pytest.raises(ValueError, match="already registered"):
        register("exact")(BaseMetric)


def _score(metric):
    return asyncio.run(metric.score(TestCase(id="c", input="q"), Sample(test_case_id="c")))


class _Raises(BaseMetric):
    kind = "raises"

    def __init__(self, error, **options):
        super().__init__(**options)
        self.error = error

    async def _evaluate(self, case, sample, repeat):
        raise self.error


def test_crashing_metric_is_invalid_but_cancellation_passes():
    result = _score(_Raises(KeyError("price")))
    assert (result.status, result.reason) == ("invalid", "KeyError: 'price'")
    for error in (asyncio.CancelledError, KeyboardInterrupt):
        with pytest.raises(error):
            _score(_Raises(error()))


@pytest.mark.parametrize(
    ("kind", "options"),
    [
        ("exact", {"name": "n", "ignore_case": True, "ignore_whitespace": True}),
        ("contains", {"name": "n", "texts": ["a"], "mode": "any", "ignore_case": True}),
        ("regex", {"name": "n", "pattern": "ı", "full_match": True, "ignore_case": True}),
        ("json_schema", {"name": "n", "schema": {"type": "object"}, "allow_fence": True}),
    ],
)
def test_describe_has_every_option_and_rebuilds(kind, options):
    description = create_metric(kind, **options).describe()
    assert description == {"kind": kind, **options}
    assert create_metric(**json.loads(json.dumps(description))).describe() == description


def test_describe_fills_in_defaults():
    options = {"ignore_case": False, "ignore_whitespace": False}
    assert create_metric("exact").describe() == {"kind": "exact", "name": "exact", **options}


@pytest.mark.parametrize(
    ("error", "options", "match"),
    [("a", {"api_key": "s3cret"}, "api_key"), ({1: "a"}, {}, "error"), (len, {}, "error"),
     ([float("nan")], {}, r"error\[0\]")],
)  # fmt: skip
def test_describe_refuses_secrets_and_non_json(error, options, match):
    class Custom(_Raises):
        def __init__(self, error, **options):
            super().__init__(error)

    with pytest.raises(ValueError, match=match) as caught:
        Custom(error, **options).describe()
    assert "s3cret" not in str(caught.value)

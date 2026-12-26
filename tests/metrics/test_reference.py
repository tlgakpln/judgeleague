"""Tests for the model-free metrics: 0 means wrong, invalid means not measured."""

import asyncio

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics.reference import Contains, ExactMatch, RegexMatch


def _score(metric, output, expected=None):
    case = TestCase(id="c", input="q", expected=expected)
    result = asyncio.run(metric.score(case, Sample(test_case_id="c", output=output)))
    assert (result.value == 1) == (result.reason is None)
    return result.value if result.status == "ok" else "invalid"


@pytest.mark.parametrize(
    ("options", "output", "expected", "value"),
    [
        ({}, "  Ankara\n", "Ankara", 1),
        ({}, "ankara", "Ankara", 0),
        ({}, "", "Ankara", 0),
        ({}, "", "", 1),
        ({}, "Ankara", None, "invalid"),
        ({}, "c\u0327ay", "\u00e7ay", 1),
        ({}, "a  b\n\tc", "a b c", 0),
        ({"ignore_whitespace": True}, "a  b\n\tc", "a b c", 1),
        ({}, "İSTANBUL", "istanbul", 0),
        ({"ignore_case": True}, "İSTANBUL", "istanbul", 1),
        ({"ignore_case": True}, "I\u0307STANBUL", "istanbul", 1),
        ({"ignore_case": True}, "İSTANBUL".lower(), "İstanbul", 1),
        ({"ignore_case": True}, "ISPARTA", "ısparta", 1),
        ({"ignore_case": True}, "z\u0307", "z", 0),
    ],
)
def test_exact(options, output, expected, value):
    assert _score(ExactMatch(**options), output, expected) == value


@pytest.mark.parametrize(
    ("options", "output", "expected", "value"),
    [
        ({}, "Başkent Ankara'dır.", "Ankara\n", 1),
        ({}, "İzmir", "Ankara", 0),
        ({}, "x", None, "invalid"),
        ({}, "x", "", "invalid"),
        ({}, "x", "  ", "invalid"),
        ({"texts": ["a", "b"]}, "a b", None, 1),
        ({"texts": ["a", "b"]}, "a", None, 0),
        ({"texts": ["a", "b"], "mode": "any"}, "b", None, 1),
        ({"texts": ["a", "b"], "mode": "any"}, "c", None, 0),
        ({"texts": ["ısparta"], "ignore_case": True}, "ISPARTA gülü", None, 1),
    ],
)
def test_contains(options, output, expected, value):
    assert _score(Contains(**options), output, expected) == value


@pytest.mark.parametrize(
    "options", [{"texts": []}, {"texts": [""]}, {"texts": "abc"}, {"texts": [1]}, {"mode": "most"}]
)
def test_contains_configuration_errors(options):
    with pytest.raises(ValueError):
        Contains(**options)


@pytest.mark.parametrize(
    ("options", "output", "value"),
    [
        ({"pattern": r"\d+"}, "yıl 2026", 1),
        ({"pattern": r"\d+", "full_match": True}, "yıl 2026", 0),
        ({"pattern": "istanbul"}, "İSTANBUL", 0),
        ({"pattern": "istanbul", "ignore_case": True}, "İSTANBUL", 1),
        ({"pattern": "ısparta", "ignore_case": True}, "ISPARTA", 1),
        ({"pattern": "ılık", "ignore_case": True}, "ilik", 1),
        ({"pattern": "[^ı]", "ignore_case": True}, "İ", 0),
    ],
)
def test_regex(options, output, value):
    assert _score(RegexMatch(**options), output) == value


def test_regex_bad_pattern():
    with pytest.raises(ValueError, match="bad pattern"):
        RegexMatch("(")


@pytest.mark.parametrize(
    ("metric", "output", "value"),
    [
        (ExactMatch(), "b", 1),
        (ExactMatch(), "c", 0),
        (ExactMatch(ignore_case=True), "A", 1),
        (Contains(), "xx b", 1),
        (Contains(), "c", 0),
        (Contains(mode="all"), "a", 1),
    ],
)
def test_any_of_several_expected_answers_is_correct(metric, output, value):
    assert _score(metric, output, ["a", "b"]) == value


def test_blank_expected_list_cannot_be_searched_for():
    assert _score(Contains(), "a", ["", " "]) == "invalid"


def test_endless_matching_is_invalid(monkeypatch):
    monkeypatch.setattr("judgeleague.metrics.reference._REGEX_TIMEOUT", 0.05)
    assert _score(RegexMatch(r"(a|aa)+$"), "a" * 60 + "b") == "invalid"


@pytest.mark.parametrize(
    ("pattern", "output", "value"),
    [("a{s}", "b", 0), ("a{s}", "a{s}", 1), ("^a{2}$", "aa", 1), (r"\{x\}", "{x}", 1)],
)
def test_regex_braces_mean_what_they_mean_in_re(pattern, output, value):
    assert _score(RegexMatch(pattern), output) == value


def test_regex_rejects_syntax_that_re_does_not_know():
    with pytest.raises(ValueError, match="bad pattern"):
        RegexMatch(r"\p{L}")

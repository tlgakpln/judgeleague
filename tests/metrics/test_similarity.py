"""Tests for the edit similarity metric."""

import asyncio
import random
import time

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics import CharacterAccuracy, Similarity, WordAccuracy, create_metric
from judgeleague.metrics.similarity import _distance


def _naive(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def test_distance_matches_the_textbook_method():
    rng = random.Random(1)
    for _ in range(1500):
        a, b = ("".join(rng.choices("abcç ", k=rng.randint(0, 90))) for _ in range(2))
        assert _distance(a, b) == _naive(a, b), (a, b)


def _score(output, expected, **options):
    case = TestCase(id="c", input="q", expected=expected)
    sample = Sample(test_case_id="c", output=output)
    return asyncio.run(Similarity(**options).score(case, sample))


@pytest.mark.parametrize(
    ("output", "expected", "options", "value", "edits"),
    [
        ("kitten", "sitting", {}, 1 - 3 / 7, 3),
        (" Ankara ", "Ankara", {}, 1, 0),
        ("IŞIK", "ışık", {"ignore_case": True}, 1, 0),
        ("a  b", "a b", {"ignore_whitespace": True}, 1, 0),
        ("abcd", ["zzzz", "abcx"], {}, 0.75, 1),
        ("", "abc", {}, 0, 3),
        ("", "  ", {}, 1, 0),
    ],
)
def test_value(output, expected, options, value, edits):
    result = _score(output, expected, **options)
    assert result.value == pytest.approx(value)
    assert (result.raw, result.unit) == (edits, "edits")


def test_long_and_missing_texts_are_invalid():
    assert "max_length" in _score("a" * 11, "a", max_length=10).reason
    assert _score("a", None).status == "invalid"


def test_the_longest_allowed_texts_are_quick():
    start = time.perf_counter()
    assert _score("ab" * 10_000, "ba" * 10_000).status == "ok"
    assert time.perf_counter() - start < 5


def test_describe():
    metric = create_metric("similarity", ignore_case=True)
    assert metric.describe()["max_length"] == 20_000
    assert create_metric(**metric.describe()).describe() == metric.describe()


@pytest.mark.parametrize(
    ("expected", "output", "value"),
    [
        ("Please cancel my order.", "please cancel my order", 1),
        ("one two three four", "one two tree four", 0.75),
        ("one two", "", 0),
        ("one", "one two three four", 0),  # more errors than words
        ("it's 9 Oak Street", "its 9 oak street", 1),
        (["nine", "9"], "9", 1),
        ("हिन्दी में", "हिन्दी मे", 0.5),
    ],
)
def test_word_accuracy(expected, output, value):
    case = TestCase(id="1", input="q", expected=expected)
    result = asyncio.run(WordAccuracy().score(case, Sample(test_case_id="1", output=output)))
    assert result.value == value


@pytest.mark.parametrize(
    ("expected", "output", "value"),
    [
        ("東京は晴れです", "東京は晴れです", 1),
        ("東京は晴れです", "京都は晴れです", 5 / 7),  # two wrong
        ("東京は晴れです", "東京は雨れです", 6 / 7),
        ("我喜欢喝茶", "我喜欢喝水", 0.8),
        ("สวัสดีครับ", "สวัสดีครัน", 0.9),
        ("東京は晴れです", " 東京 は\u3000晴れ\nです。 ", 1),
        ("สวัสดี ครับ", "สวัสดี\u200bครับ", 1),
        ("ＡＢＣ １２３", "abc123", 1),
        ("東京", "", 0),
        ("雨", "大雨です", 0),  # more errors than characters
        (["九", "9"], "9", 1),
    ],
)
def test_character_accuracy(expected, output, value):
    case = TestCase(id="1", input="q", expected=expected)
    sample = Sample(test_case_id="1", output=output)
    result = asyncio.run(CharacterAccuracy().score(case, sample))
    assert result.value == pytest.approx(value)
    assert result.unit == "CER" and (result.reason is None) == (value == 1)


def test_character_accuracy_reason_missing_expected_and_long_texts():
    metric = create_metric("character_accuracy")

    def score(expected, output):
        case = TestCase(id="1", input="q", expected=expected)
        return asyncio.run(metric.score(case, Sample(test_case_id="1", output=output)))

    assert score("我喜欢喝茶", "我喜欢喝水").reason == "1 character error(s), CER 0.20"
    for expected in (None, " 。 "):
        result = score(expected, "x")
        assert result.status == "invalid"
        assert result.reason == "the test case has no expected characters"
    long = "東京は晴れです。" * 700
    assert score(long, long.replace("晴", "雨")).value == pytest.approx(6 / 7)

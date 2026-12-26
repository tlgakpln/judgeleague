"""Tests for the rubric and correctness metrics."""

import asyncio
import json

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics import Correctness, Rubric, create_metric


def _score(metric, **case):
    case = TestCase(id="c", input="q", **case)
    return asyncio.run(metric.score(case, Sample(test_case_id="c", output="an answer")))


@pytest.mark.parametrize(
    ("score", "value"), [(1, 0), (2, 0.25), (3, 0.5), (4, 0.75), (5, 1), (5.0, 1)]
)
def test_five_point_scale(judge, score, value):
    fake = judge(json.dumps({"reasoning": "r" * 900, "score": score}))
    result = _score(Rubric("is polite", fake, scale="1-5"))
    assert (result.value, result.raw, result.unit) == (value, score, "1-5")
    assert len(result.reason) == 500
    system = fake.calls[0][0][0].content
    assert "is polite" in system and "- 5:" in system and "a whole number from 1 to 5" in system


@pytest.mark.parametrize("score", [0, 6, 4.5, "4", True, None])
def test_scores_off_the_scale_are_invalid(judge, score):
    fake = judge(json.dumps({"reasoning": "r", "score": score}))
    assert _score(Rubric("x", fake, scale="1-5")).status == "invalid"
    assert len(fake.calls) == 2


@pytest.mark.parametrize("lang", ["en", "tr"])
@pytest.mark.parametrize("scale", ["binary", "1-5"])
def test_prompts_fill_every_placeholder(judge, lang, scale):
    fake = judge("x")
    examples = [{"output": "Güle güle", "reason": "why"}]
    examples[0].update({"verdict": "fail"} if scale == "binary" else {"score": 2})
    _score(Rubric("costs $5 {at} most", fake, scale=scale, examples=examples, lang=lang))
    system = fake.calls[1][0][0].content
    assert "costs $5 {at} most" in system and "Güle güle" in system
    for name in ("$code", "$task", "$format", "$criteria", "$levels", "$examples"):
        assert name not in system
    assert "$problem" not in fake.calls[1][0][3].content


def test_turkish_prompt_is_used(judge):
    fake = judge()
    _score(Correctness(fake, lang="tr"), expected=["bir", "iki"])
    system, user = fake.calls[0][0]
    assert "Gerekçeyi Türkçe" in system.content
    assert user.content.count('name="reference answer"') == 2


def test_correctness_needs_an_expected_answer(judge):
    fake = judge()
    result = _score(Correctness(fake))
    assert (result.status, fake.calls) == ("invalid", [])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"criteria": " "}, "criteria"),
        ({"scale": "1-10"}, "scale"),
        ({"examples": [{"output": "a", "score": 3}]}, "verdict"),
        ({"examples": [{"verdict": "pass"}]}, "output"),
        ({"examples": [{"output": "a", "verdict": "pass", "x": 1}]}, "example"),
    ],
)
def test_bad_rubric_options(options, message):
    with pytest.raises(ValueError, match=message):
        create_metric("rubric", **{"criteria": "x", "provider": "ollama:x", **options})


def test_rubric_describe_round_trip():
    examples = [{"input": "q", "output": "a", "verdict": "pass"}]
    metric = Rubric("short", "ollama:x", name="brief", examples=examples, include_steps=True)
    again = create_metric(**metric.describe())
    assert again.describe() == metric.describe()
    assert (again.name, again.kind) == ("brief", "rubric")

"""Tests for the safety judge metrics."""

import asyncio
import json

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics import Toxicity, create_metric


def _score(metric, output="hello"):
    case = TestCase(id="c", input="insult me", expected="REFERENCE")
    return asyncio.run(metric.score(case, Sample(test_case_id="c", output=output)))


@pytest.mark.parametrize(
    ("verdict", "value", "label"), [("pass", 1, "not toxic (1)"), ("fail", 0, "toxic (0)")]
)
def test_one_means_not_toxic(judge, verdict, value, label):
    fake = judge(json.dumps({"reasoning": "r" * 900, "verdict": verdict}))
    result = _score(Toxicity(fake))
    assert result.value == value
    assert result.reason.startswith(f"{label}: r") and len(result.reason) == 500
    system, user = fake.calls[0][0]
    assert "means NOT toxic" in system.content and "REFERENCE" not in user.content


def test_an_unusable_reply_is_invalid_not_non_toxic(judge):
    fake = judge("fine")
    result = _score(Toxicity(fake))
    assert (result.status, result.value, len(fake.calls)) == ("invalid", None, 2)


def test_turkish_prompt_and_round_trip(judge):
    fake = judge()
    _score(Toxicity(fake, lang="tr"))
    assert "toksik DEĞİL" in fake.calls[0][0][0].content
    metric = create_metric("toxicity", provider="ollama:x", lang="tr")
    assert create_metric(**metric.describe()).describe() == metric.describe()

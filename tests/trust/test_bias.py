"""Bias hints: length and same vendor family."""

import numpy as np
import pytest

from judgeleague.trust.bias import family_hint, length_correlation, length_hint, vendor_family


def test_a_judge_that_rewards_length_is_reported():
    lengths = np.arange(60)
    checked, warning = length_hint(lengths, (lengths > 30).astype(float))
    assert checked and "longer outputs get higher scores" in warning
    assert "human labels can tell" in warning
    checked, warning = length_hint(lengths, (lengths < 30).astype(float))
    assert "lower scores" in warning


def test_no_hint_when_longer_answers_are_truly_better():
    rng = np.random.default_rng(0)
    lengths = rng.integers(10, 500, 80).astype(float)
    labels = (lengths > 250).astype(float)
    flips = rng.random(80) < 0.05
    scores = np.where(flips, 1 - labels, labels)
    assert length_hint(lengths, scores)[1] is not None
    assert length_hint(lengths, scores, labels) == (True, None)


def test_length_is_not_checked_without_enough_variation_or_cases():
    assert length_hint([1, 2, 3], [0, 1, 1]) == (False, None)
    assert length_hint([5] * 40, [0, 1] * 20) == (False, None)
    assert length_hint(list(range(40)), [1] * 40) == (False, None)
    assert length_correlation([1, 2, 3, 4], [1, 2, 3, 4]) == (pytest.approx(1), 0.0)


def test_chance_alone_rarely_gives_a_length_hint():
    rng = np.random.default_rng(2)
    found = sum(
        length_hint(rng.random(40), (rng.random(40) < 0.8).astype(float))[1] is not None
        for _ in range(500)
    )
    assert found <= 10


@pytest.mark.parametrize(
    "model, family",
    [
        ("anthropic:claude-x", "Anthropic"),
        ("openrouter:meta-llama/llama-4", "Meta"),
        ("ollama:gemma3:4b", "Google"),
        ("openai:o3-mini", "OpenAI"),
        ("gpt-5-2026-01-01", "OpenAI"),
        ("ollama:my-model", None),
        ("unknown", None),
    ],
)
def test_vendor_family(model, family):
    assert vendor_family(model) == family


def test_same_family():
    checked, warning = family_hint({"openai:gpt-a"}, {"gpt-b-2026"})
    assert checked and "OpenAI" in warning
    assert family_hint({"anthropic:claude-a"}, {"gpt-b"}) == (True, None)
    assert family_hint({"unknown"}, {"gpt-b"}) == (False, None)
    assert family_hint({"openai:gpt-a"}, set()) == (False, None)

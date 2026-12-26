"""A fake judge and a clean working directory for the tests of the pipeline."""

import json

import pytest

from judgeleague.core.types import Completion, TestCase

pytest_plugins = ["pytester"]


class FakeJudge:
    """Fails a reply that contains one of `fails`, passes everything else; keeps its calls."""

    def __init__(self, model="judge-1", returned=None, fails=("BAD",), error=None, cost=0.5):
        self.model, self.returned = model, returned or model
        self.id = f"fake:{model}"
        self.fails, self.error, self.cost = fails, error, cost
        self.calls = []

    async def complete(self, messages, *, repeat=0, **params):
        data = str(messages[-1].content)
        self.calls.append((data, repeat, params))
        if self.error:
            raise self.error
        verdict = "fail" if any(word in data for word in self.fails) else "pass"
        return Completion(
            text=json.dumps({"reasoning": "because", "verdict": verdict}),
            model=self.returned,
            stop_reason="stop",
            input_tokens=10,
            output_tokens=5,
            cost_usd=self.cost,
            latency_ms=1,
        )

    async def aclose(self):
        pass


@pytest.fixture
def fake_judge():
    return FakeJudge


@pytest.fixture
def cases():
    return [TestCase(id=f"c{i}", input=f"question {i}", expected=f"c{i}") for i in range(4)]


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """eval.lock and the store go to their default places, inside a temporary folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path

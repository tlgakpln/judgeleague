"""A fake judge provider for the judge metric tests."""

import json

import pytest

from judgeleague.core.types import Completion

PASS = json.dumps({"reasoning": "fine", "verdict": "pass"})


class FakeJudge:
    """Answers with the given replies in turn; the last one is repeated."""

    model = "judge-1"
    id = "fake:judge-1"

    def __init__(self, *replies, stop_reason="stop"):
        self.replies = list(replies) or [PASS]
        self.stop_reason = stop_reason
        self.calls = []

    async def complete(self, messages, *, repeat=0, **params):
        self.calls.append((list(messages), repeat, params))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return Completion(
            text=reply,
            model=self.model,
            stop_reason=self.stop_reason,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.5,
            latency_ms=1,
        )

    async def aclose(self):
        pass


@pytest.fixture
def judge():
    return FakeJudge

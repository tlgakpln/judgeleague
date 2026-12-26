"""Shared fake HTTP layer for provider tests."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "providers"


class FakeAPI:
    """Replays queued responses (the last one repeats) and records requests; time is simulated."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.sleeps = []
        self.now = 0.0
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)

    @property
    def body(self):
        return json.loads(self.requests[-1].content)

    @property
    def options(self):
        return {"client": self.client, "sleep": self.sleep, "clock": lambda: self.now}


@pytest.fixture
def fake_api():
    return lambda *replies: FakeAPI(replies)


@pytest.fixture
def recorded():
    return lambda name: json.loads((_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch):
    for name in ("OPENAI", "ANTHROPIC", "GEMINI", "OPENROUTER", "OLLAMA", "VLLM"):
        monkeypatch.delenv(f"{name}_API_KEY", raising=False)

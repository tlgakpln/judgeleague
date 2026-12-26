"""Tests for the Anthropic provider."""

import asyncio
import base64

import httpx
import pytest

from judgeleague.core.types import Attachment, Message
from judgeleague.providers.anthropic import Anthropic
from judgeleague.providers.base import ProviderError

_ASK = [Message(role="user", content="hi")]


def _run(fake_api, data, messages=_ASK, **params):
    api = fake_api(httpx.Response(200, json=data))
    provider = Anthropic("claude-x", **api.options)
    return api, asyncio.run(provider.complete(messages, **params))


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch, _no_real_keys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")


def test_request_and_response(fake_api, recorded):
    messages = [
        Message(role="system", content="Be brief."),
        Message(role="user", content="a"),
        Message(role="assistant", content="b"),
        Message(role="user", content="c"),
    ]
    api, result = _run(fake_api, recorded("anthropic_message"), messages)
    request = api.requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "fake"
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert api.body == {
        "model": "claude-x",
        "max_tokens": 4096,
        "system": "Be brief.",
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
    }
    assert (result.text, result.model, result.stop_reason) == (
        "Merhaba!",
        "claude-x-20260101",
        "stop",
    )
    assert (result.input_tokens, result.output_tokens, result.fingerprint) == (115, 7, None)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [("stop_sequence", "stop"), ("max_tokens", "length"),
     ("model_context_window_exceeded", "length"), ("refusal", "refusal"),
     ("tool_use", "other"), ("pause_turn", "other"), (None, "other")],
)  # fmt: skip
def test_stop_reasons(fake_api, recorded, reason, expected):
    data = {**recorded("anthropic_message"), "stop_reason": reason, "content": []}
    _, result = _run(fake_api, data)
    assert (result.stop_reason, result.text) == (expected, "")


@pytest.mark.parametrize("name", ["temperature", "top_p", "top_k"])
def test_sampling_parameters_are_refused_locally(fake_api, recorded, name):
    with pytest.raises(ValueError, match=name):
        _run(fake_api, recorded("anthropic_message"), **{name: 1})


@pytest.mark.parametrize(
    "messages",
    [[], [Message(role="system", content="s")], [*_ASK, Message(role="assistant", content="{")]],
)
def test_must_end_with_user(fake_api, recorded, messages):
    with pytest.raises(ValueError, match="end with a user message"):
        _run(fake_api, recorded("anthropic_message"), messages)


def test_images_and_no_audio(fake_api, recorded, tmp_path):
    (tmp_path / "a.png").write_bytes(b"png")
    local = Attachment.from_path(tmp_path / "a.png")
    remote = Attachment(kind="image", uri="https://example.test/b.png", mime="image/png")
    parts = [{"type": "image", "attachment": a} for a in (local, remote)]
    api, _ = _run(fake_api, recorded("anthropic_message"), [Message(role="user", content=parts)])
    first, second = api.body["messages"][0]["content"]
    data = base64.b64encode(b"png").decode()
    assert first["source"] == {"type": "base64", "media_type": "image/png", "data": data}
    assert second["source"] == {"type": "url", "url": remote.uri}

    audio = Attachment(kind="audio", uri="a.wav", mime="audio/wav")
    message = Message(role="user", content=[{"type": "audio", "attachment": audio}])
    with pytest.raises(ValueError, match="audio"):
        _run(fake_api, recorded("anthropic_message"), [message])


def test_error_body_and_missing_key(fake_api, monkeypatch):
    body = {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}}
    api = fake_api(httpx.Response(404, headers={"request-id": "req_1"}, json=body))
    with pytest.raises(ProviderError, match="no such model.*404.*req_1"):
        asyncio.run(Anthropic("claude-x", **api.options).complete(_ASK))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        Anthropic("claude-x")

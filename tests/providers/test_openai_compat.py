"""Tests for the OpenAI-compatible provider."""

import asyncio
import base64

import httpx
import pytest

from judgeleague.core.types import Attachment, Message
from judgeleague.providers.base import ProviderError
from judgeleague.providers.openai_compat import OpenAICompatible

_ASK = [Message(role="user", content="hi")]


def _run(fake_api, data, messages=_ASK, params=None, **kwargs):
    api = fake_api(httpx.Response(200, json=data))
    kwargs.setdefault("api_key", "fake")
    provider = OpenAICompatible("gpt-x", **api.options, **kwargs)
    return api, asyncio.run(provider.complete(messages, **(params or {})))


def test_request_and_response(fake_api, recorded):
    api, result = _run(fake_api, recorded("openai_chat"), params={"max_tokens": 9, "seed": 1})
    assert str(api.requests[0].url) == "https://api.openai.com/v1/chat/completions"
    assert api.requests[0].headers["authorization"] == "Bearer fake"
    assert api.body == {
        "model": "gpt-x",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 9,
        "seed": 1,
    }
    assert (result.text, result.model, result.fingerprint) == (
        "Merhaba!",
        "gpt-x-2026-01-01",
        "fp_123",
    )
    assert (result.stop_reason, result.input_tokens, result.output_tokens) == ("stop", 12, 4)
    assert result.cost_usd is None
    assert result.latency_ms >= 0


def test_other_hosts_keep_max_tokens_and_use_their_own_key(fake_api, recorded, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini")
    url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    api, _ = _run(
        fake_api,
        recorded("openai_chat"),
        params={"max_tokens": 9},
        base_url=url,
        api_key=None,
        api_key_env="GEMINI_API_KEY",
    )
    assert api.body["max_tokens"] == 9
    assert api.requests[0].headers["authorization"] == "Bearer fake-gemini"
    assert str(api.requests[0].url) == url + "chat/completions"
    with pytest.raises(ProviderError, match="api_key_env"):
        OpenAICompatible("m", base_url=url)


def test_key_is_optional_only_locally(fake_api, recorded, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai")
    api, _ = _run(
        fake_api, recorded("openai_chat"), base_url="http://localhost:11434/v1", api_key=None
    )
    assert "authorization" not in api.requests[0].headers
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAICompatible("m")


@pytest.mark.parametrize(
    ("finish", "refusal", "expected"),
    [("stop", None, "stop"), ("length", None, "length"), ("content_filter", None, "refusal"),
     ("stop", "no", "refusal"), ("tool_calls", None, "other"), (None, None, "other")],
)  # fmt: skip
def test_stop_reasons_and_null_content(fake_api, recorded, finish, refusal, expected):
    data = recorded("openai_chat")
    data["choices"][0] = {"finish_reason": finish, "message": {"content": None, "refusal": refusal}}
    _, result = _run(fake_api, data)
    assert result.stop_reason == expected
    assert result.text == (refusal or "")


def test_media_parts(fake_api, recorded, tmp_path):
    (tmp_path / "a.png").write_bytes(b"png")
    (tmp_path / "a.mp3").write_bytes(b"mp3")
    image = Attachment.from_path(tmp_path / "a.png")
    audio = Attachment.from_path(tmp_path / "a.mp3")
    remote = Attachment(kind="image", uri="https://example.test/b.png", mime="image/png")
    parts = [
        {"type": "text", "text": "look"},
        {"type": "image", "attachment": image},
        {"type": "image", "attachment": remote},
        {"type": "audio", "attachment": audio},
    ]
    api, _ = _run(fake_api, recorded("openai_chat"), [Message(role="user", content=parts)])
    _, local, url, sound = api.body["messages"][0]["content"]
    assert local["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(b"png").decode()
    assert url["image_url"]["url"] == remote.uri
    assert sound["input_audio"] == {"data": base64.b64encode(b"mp3").decode(), "format": "mp3"}


@pytest.mark.parametrize(
    ("uri", "mime", "match"),
    [("https://example.test/a.wav", "audio/wav", "unsupported"),
     ("a.ogg", "audio/ogg", "unsupported"), ("missing.wav", "audio/wav", "cannot read")],
)  # fmt: skip
def test_bad_audio(fake_api, recorded, uri, mime, match):
    audio = Attachment(kind="audio", uri=uri, mime=mime)
    message = Message(role="user", content=[{"type": "audio", "attachment": audio}])
    with pytest.raises(ValueError, match=match):
        _run(fake_api, recorded("openai_chat"), [message])


def test_changed_file_is_refused(fake_api, recorded, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"before")
    attachment = Attachment.from_path(path)
    path.write_bytes(b"after")
    message = Message(role="user", content=[{"type": "image", "attachment": attachment}])
    with pytest.raises(ValueError, match="sha256"):
        _run(fake_api, recorded("openai_chat"), [message])

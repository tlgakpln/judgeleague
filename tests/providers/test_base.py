"""Tests for retries, errors and caching shared by all providers."""

import asyncio
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from judgeleague.core.cache import Cache
from judgeleague.core.types import Attachment, Message
from judgeleague.providers.anthropic import Anthropic
from judgeleague.providers.base import ProviderError
from judgeleague.providers.openai_compat import OpenAICompatible

_KEY = "sk-fake-secret-123"
_ASK = [Message(role="user", content="hi")]


@pytest.fixture
def ok(recorded):
    return httpx.Response(200, json=recorded("openai_chat"))


def _provider(api, **kwargs):
    return OpenAICompatible("m", api_key=_KEY, **api.options, **kwargs)


def _ask(provider, **kwargs):
    return asyncio.run(provider.complete(_ASK, **kwargs))


def _error(status, headers=None, message="nope"):
    return httpx.Response(status, headers=headers, json={"error": {"message": message}})


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("x"), httpx.ReadTimeout("x"), _error(408), _error(409), _error(429),
     _error(500), _error(529), _error(400, {"x-should-retry": "true"})],
)  # fmt: skip
def test_retries_then_succeeds(fake_api, ok, failure):
    api = fake_api(failure, ok)
    assert _ask(_provider(api)).text == "Merhaba!"
    assert len(api.requests) == 2
    assert 0.5 <= api.sleeps[0] <= 2


@pytest.mark.parametrize(
    "failure",
    [_error(400), _error(401), _error(500, {"x-should-retry": "false"}),
     _error(429, {"retry-after": "61"}), _error(429, {"retry-after": "inf"})],
)  # fmt: skip
def test_fails_right_away(fake_api, failure):
    api = fake_api(failure)
    with pytest.raises(ProviderError):
        _ask(_provider(api))
    assert (len(api.requests), api.sleeps) == (1, [])


def test_gives_up_after_max_retries(fake_api):
    api = fake_api(httpx.ConnectError("x"))
    with pytest.raises(ProviderError, match="ConnectError"):
        _ask(_provider(api))
    assert len(api.requests) == 3
    assert all(0.5 <= s <= 8 for s in api.sleeps)


def test_retry_after_seconds_and_date(fake_api, ok):
    later = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    api = fake_api(_error(429, {"retry-after": "7"}), _error(503, {"retry-after": later}), ok)
    _ask(_provider(api))
    assert 7 <= api.sleeps[0] <= 8
    assert 25 < api.sleeps[1] <= 31


def test_error_details_without_the_key(fake_api):
    reply = _error(401, {"x-request-id": "req_9"}, f"bad key {_KEY}")
    provider = _provider(fake_api(reply))
    with pytest.raises(ProviderError) as caught:
        _ask(provider)
    error = caught.value
    assert (error.provider, error.status, error.request_id) == ("openai:m", 401, "req_9")
    assert "bad key ***" in str(error)
    assert _KEY not in str(error) + repr(error) + repr(provider)


@pytest.mark.parametrize(
    "reply",
    [httpx.Response(200, text="<html>"), httpx.Response(200, json={}),
     httpx.Response(200, json={"choices": []}), httpx.Response(200, json=[1])],
)  # fmt: skip
def test_unexpected_success_body(fake_api, reply):
    with pytest.raises(ProviderError, match="unexpected response body"):
        _ask(_provider(fake_api(reply)))


def test_bad_key_characters_are_not_echoed(fake_api):
    with pytest.raises(ProviderError) as caught:
        OpenAICompatible("m", api_key="sk-a\nb")
    assert "sk-a" not in str(caught.value)


def test_each_repeat_is_cached_separately(fake_api, recorded, tmp_path):
    replies = []
    for text in ("first", "second"):
        data = recorded("openai_chat")
        data["choices"][0]["message"]["content"] = text
        replies.append(httpx.Response(200, json=data))
    api = fake_api(*replies)
    provider = _provider(api, cache=Cache(tmp_path))
    assert _ask(provider, repeat=0).text == "first"
    assert _ask(provider, repeat=1).text == "second"
    assert _ask(provider, repeat=0).text == "first"
    assert _ask(provider, repeat=1).text == "second"
    assert len(api.requests) == 2
    assert all(_KEY not in p.read_text(encoding="utf-8") for p in tmp_path.iterdir())


def test_refusals_and_errors_are_not_cached(fake_api, recorded, tmp_path):
    data = recorded("openai_chat")
    data["choices"][0]["finish_reason"] = "content_filter"
    api = fake_api(httpx.Response(200, json=data))
    provider = _provider(api, cache=Cache(tmp_path))
    _ask(provider)
    _ask(provider)
    assert len(api.requests) == 2
    assert list(tmp_path.iterdir()) == []


def test_missing_usage_is_unknown_and_not_an_error(fake_api, recorded):
    data = recorded("openai_chat")
    del data["usage"]
    result = _ask(_provider(fake_api(httpx.Response(200, json=data)), price=(1, 1)))
    assert (result.text, result.input_tokens, result.output_tokens) == ("Merhaba!", None, None)
    assert result.cost_usd is None


def test_cost_and_cached_flag(fake_api, ok, tmp_path):
    api = fake_api(ok)
    first = _ask(_provider(api, cache=Cache(tmp_path), price=(2, 5)))
    assert (first.cached, first.cost_usd) == (False, pytest.approx((12 * 2 + 4 * 5) / 1e6))
    # A new price finds the same entry.
    second = _ask(_provider(api, cache=Cache(tmp_path), price=(3, 5)))
    assert (second.cached, second.cost_usd) == (True, 0)
    assert (len(api.requests), second.text) == (1, first.text)


@pytest.mark.parametrize(
    "options",
    [{"price": (1,)}, {"price": (-1, 1)}, {"price": (1, float("nan"))}, {"max_concurrency": 0}],
)
def test_bad_options(fake_api, ok, options):
    with pytest.raises(ValueError):
        _provider(fake_api(ok), **options)


def _image(path, sha256=None):
    attachment = Attachment(kind="image", uri=str(path), mime="image/png", sha256=sha256)
    return [Message(role="user", content=[{"type": "image", "attachment": attachment}])]


def test_cache_key_follows_what_is_sent(fake_api, ok, tmp_path):
    api = fake_api(ok)

    def requests(messages=_ASK, provider=OpenAICompatible, key=_KEY, **params):
        before = len(api.requests)
        one = provider("m", api_key=key, cache=Cache(tmp_path / "c"), **api.options)
        asyncio.run(one.complete(messages, **params))
        return len(api.requests) - before

    assert (requests(), requests(), requests(key="other")) == (1, 0, 0)
    assert (requests(seed=1, n=1), requests(n=1, seed=1), requests(seed=2)) == (1, 0, 1)
    (tmp_path / "1.png").write_bytes(b"same")
    (tmp_path / "2.png").write_bytes(b"same")
    assert (requests(_image(tmp_path / "1.png")), requests(_image(tmp_path / "2.png"))) == (1, 0)
    (tmp_path / "2.png").write_bytes(b"other")
    assert requests(_image(tmp_path / "2.png")) == 1
    url = "https://example.test/a.png"
    assert (requests(_image(url)), requests(_image(url)), requests(_image(url, "ab"))) == (1, 0, 1)


def test_anthropic_key_has_version_and_default_max_tokens(
    fake_api, recorded, tmp_path, monkeypatch
):
    api = fake_api(httpx.Response(200, json=recorded("anthropic_message")))

    def requests(**params):
        before = len(api.requests)
        _ask(Anthropic("m", api_key=_KEY, cache=Cache(tmp_path), **api.options), **params)
        return len(api.requests) - before

    assert (requests(), requests(), requests(max_tokens=4096)) == (1, 0, 0)
    monkeypatch.setattr("judgeleague.providers.anthropic._DEFAULT_MAX_TOKENS", 9)
    assert requests() == 1
    monkeypatch.setattr(Anthropic, "_api_version", "2027-01-01")
    assert requests() == 1


def test_cache_hit_skips_base64_but_not_the_declared_digest(fake_api, ok, tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    path.write_bytes(b"png")
    api = fake_api(ok)
    provider = _provider(api, cache=Cache(tmp_path / "c"))
    asyncio.run(provider.complete(_image(path)))
    monkeypatch.setattr("judgeleague.providers.base.encode_attachment", None)
    assert asyncio.run(provider.complete(_image(path))).cached
    with pytest.raises(ValueError, match="sha256"):
        asyncio.run(provider.complete(_image(path, "0" * 64)))
    assert len(api.requests) == 1


def test_file_changed_while_waiting_is_refused(fake_api, ok, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"before")
    api = fake_api(_error(500), ok)

    async def sleep(seconds):
        path.write_bytes(b"after")

    api.sleep = sleep
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(_provider(api, cache=Cache(tmp_path / "c")).complete(_image(path)))

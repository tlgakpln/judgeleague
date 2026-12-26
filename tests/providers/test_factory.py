"""Tests for building providers from text."""

import asyncio

import httpx
import pytest

from judgeleague import Anthropic, Message, ProviderError, create_provider

_ASK = [Message(role="user", content="hi")]

_HOSTS = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "gemini": "generativelanguage.googleapis.com",
    "ollama": "localhost",
    "openrouter": "openrouter.ai",
    "vllm": "localhost",
}


@pytest.fixture
def _all_keys(monkeypatch):
    for kind in _HOSTS:
        monkeypatch.setenv(f"{kind.upper()}_API_KEY", f"fake-{kind}")


def _sent(fake_api, recorded, kind, **options):
    api = fake_api(
        httpx.Response(
            200, json=recorded("anthropic_message" if kind == "anthropic" else "openai_chat")
        )
    )
    provider = create_provider(f"{kind}:gemma3:4b", **api.options, **options)
    asyncio.run(provider.complete(_ASK))
    assert (provider.id, api.body["model"]) == (f"{kind}:gemma3:4b", "gemma3:4b")
    return api.requests[0]


@pytest.mark.parametrize("kind", _HOSTS)
def test_each_kind_uses_its_own_host_and_key(fake_api, recorded, _all_keys, kind):
    request = _sent(fake_api, recorded, kind)
    assert request.url.host == _HOSTS[kind]
    header = request.headers.get("x-api-key") or request.headers["authorization"]
    assert header.removeprefix("Bearer ") == f"fake-{kind}"


@pytest.mark.parametrize("kind", _HOSTS)
def test_environment_keys_never_go_to_another_host(fake_api, recorded, _all_keys, kind):
    url = "https://proxy.test/v1"
    if kind in ("ollama", "vllm"):  # often run without a key on another machine
        assert "authorization" not in _sent(fake_api, recorded, kind, base_url=url).headers
    else:
        with pytest.raises(ProviderError, match=f"{kind}:m: missing API key"):
            create_provider(f"{kind}:m", base_url=url)
    variable = f"{kind.upper()}_API_KEY"
    request = _sent(fake_api, recorded, kind, base_url=url, api_key_env=variable)
    assert f"fake-{kind}" in str(request.headers.raw)


def test_local_servers_need_no_key(fake_api, recorded):
    assert "authorization" not in _sent(fake_api, recorded, "ollama").headers


@pytest.mark.parametrize("spec", ["nope:m", "gpt-x", ""])
def test_unknown_kind_lists_the_known_ones(spec):
    with pytest.raises(ValueError, match="anthropic, gemini, ollama, openai, openrouter, vllm"):
        create_provider(spec)


def test_missing_model_and_class():
    with pytest.raises(ValueError, match="missing model"):
        create_provider("ollama:")
    assert isinstance(create_provider("anthropic:m", api_key="fake"), Anthropic)

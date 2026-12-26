"""Build a provider from text such as "openai:gpt-x" or "ollama:gemma3:4b"."""

from urllib.parse import urlsplit

from judgeleague.providers.anthropic import Anthropic
from judgeleague.providers.base import HTTPProvider
from judgeleague.providers.openai_compat import OpenAICompatible, is_local

# kind: (base URL, key variable, key required)
_OPENAI_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", True),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        True,
    ),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", False),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY", False),
}


def create_provider(spec: str, **options) -> HTTPProvider:
    """Build a provider from "kind:model"; options go to its class.

    With another base_url the kind's key variable is not read: pass api_key or api_key_env.
    """
    kind, _, model = spec.partition(":")
    known = sorted(["anthropic", *_OPENAI_COMPATIBLE])
    if kind not in known:
        raise ValueError(f"unknown provider {kind!r}; use kind:model with {', '.join(known)}")
    if not model:
        raise ValueError(f"missing model in {spec!r}; use {kind}:model")
    if kind == "anthropic":
        return Anthropic(model, **options)
    default_url, key_env, key_required = _OPENAI_COMPATIBLE[kind]
    url = options.setdefault("base_url", default_url)
    same_host = urlsplit(url).hostname == urlsplit(default_url).hostname
    if same_host or (is_local(url) and is_local(default_url)):
        options.setdefault("api_key_env", key_env)
    options.setdefault("key_required", key_required)
    return OpenAICompatible(model, kind=kind, **options)

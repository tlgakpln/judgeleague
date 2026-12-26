"""Provider for the native Anthropic Messages API."""

from collections.abc import Callable, Sequence
from typing import cast
from urllib.parse import urlsplit

from judgeleague.core.types import Attachment, Message, TextPart
from judgeleague.providers.base import HTTPProvider

_API_VERSION = "2026-10-21"
_DEFAULT_MAX_TOKENS = 4096
_SAMPLING_PARAMS = ("temperature", "top_p", "top_k")
_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "refusal",
}


def _image(attachment: Attachment, encode: Callable[[Attachment], str]) -> dict:
    if attachment.is_remote:
        source = {"type": "url", "url": attachment.uri}
    else:
        source = {"type": "base64", "media_type": attachment.mime, "data": encode(attachment)}
    return {"type": "image", "source": source}


def _content(message: Message, encode: Callable[[Attachment], str]) -> str | list[dict]:
    if isinstance(message.content, str):
        return message.content
    blocks = []
    for part in message.content:
        if part.type == "text":
            blocks.append({"type": "text", "text": part.text})
        elif part.type == "image":
            blocks.append(_image(part.attachment, encode))
        else:
            raise ValueError("unsupported content: the Anthropic API does not accept audio")
    return blocks


def _system_text(message: Message) -> str:
    if isinstance(message.content, str):
        return message.content
    if any(part.type != "text" for part in message.content):
        raise ValueError("unsupported content: system messages can only hold text")
    return "".join(cast(TextPart, part).text for part in message.content)  # checked above


class Anthropic(HTTPProvider):
    """Claude models through POST /v1/messages.

    ANTHROPIC_API_KEY is read only for api.anthropic.com; elsewhere pass api_key or api_key_env.
    """

    kind = "anthropic"
    _request_id_header = "request-id"
    _api_version = _API_VERSION

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        api_key_env: str | None = None,
        **options,
    ) -> None:
        if urlsplit(base_url).hostname == "api.anthropic.com":
            api_key_env = api_key_env or "ANTHROPIC_API_KEY"
        super().__init__(model, base_url=base_url, api_key=api_key, key_env=api_key_env, **options)

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "anthropic-version": _API_VERSION}

    def _build_request(
        self, messages: Sequence[Message], params: dict, encode: Callable[[Attachment], str]
    ) -> tuple[str, dict]:
        for name in _SAMPLING_PARAMS:
            if name in params:
                raise ValueError(
                    f"{name} is not accepted by Anthropic API version {_API_VERSION}; remove it"
                )
        turns = [message for message in messages if message.role != "system"]
        if not turns or turns[-1].role != "user":
            raise ValueError("the conversation must end with a user message")
        body = {"max_tokens": _DEFAULT_MAX_TOKENS, **params, "model": self.model}
        body["messages"] = [{"role": m.role, "content": _content(m, encode)} for m in turns]
        system = [_system_text(m) for m in messages if m.role == "system"]
        if system:
            body["system"] = "\n\n".join(system)
        return "/v1/messages", body

    def _read_response(self, data: dict) -> dict:
        usage = data.get("usage") or {}
        input_tokens = usage.get("input_tokens")
        if input_tokens is not None:  # it leaves out what the prompt cache wrote or read
            for name in ("cache_creation_input_tokens", "cache_read_input_tokens"):
                input_tokens += usage.get(name) or 0
        return {
            "text": "".join(b["text"] for b in data["content"] if b["type"] == "text"),
            "model": data["model"],
            "stop_reason": _STOP_REASONS.get(data["stop_reason"], "other"),
            "input_tokens": input_tokens,
            "output_tokens": usage.get("output_tokens"),
        }

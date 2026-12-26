"""Provider for OpenAI-compatible chat APIs (OpenAI, Gemini, Ollama, vLLM, OpenRouter)."""

from collections.abc import Callable, Sequence
from urllib.parse import urlsplit

from judgeleague.core.types import Attachment, Message
from judgeleague.providers.base import HTTPProvider

_STOP_REASONS = {"stop": "stop", "length": "length", "content_filter": "refusal"}
_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/vnd.wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}


def is_local(url: str) -> bool:
    """True for a server on this machine."""
    host = urlsplit(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def _image(attachment: Attachment, encode: Callable[[Attachment], str]) -> dict:
    url = attachment.uri
    if not attachment.is_remote:
        url = f"data:{attachment.mime};base64,{encode(attachment)}"
    return {"type": "image_url", "image_url": {"url": url}}


def _audio(attachment: Attachment, encode: Callable[[Attachment], str]) -> dict:
    format_ = _AUDIO_FORMATS.get(attachment.mime)
    if attachment.is_remote or not format_:
        raise ValueError(f"unsupported audio {attachment.uri}: only local wav or mp3 files")
    data = encode(attachment)
    return {"type": "input_audio", "input_audio": {"data": data, "format": format_}}


def _message(message: Message, encode: Callable[[Attachment], str]) -> dict:
    content: str | list = message.content
    if not isinstance(content, str):
        content = [
            {"type": "text", "text": part.text}
            if part.type == "text"
            else (_image if part.type == "image" else _audio)(part.attachment, encode)
            for part in content
        ]
    return {"role": message.role, "content": content}


class OpenAICompatible(HTTPProvider):
    """Chat completions on any OpenAI-compatible server.

    OPENAI_API_KEY is read only for api.openai.com, so that it never reaches another host
    by accident; elsewhere pass api_key or api_key_env. Localhost needs no key.
    """

    _request_id_header = "x-request-id"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str | None = None,
        key_required: bool | None = None,
        kind: str = "openai",
        **options,
    ) -> None:
        self.kind = kind
        self._is_openai = urlsplit(base_url).hostname == "api.openai.com"
        super().__init__(
            model,
            base_url=base_url,
            api_key=api_key,
            key_env=api_key_env or ("OPENAI_API_KEY" if self._is_openai else None),
            key_required=not is_local(base_url) if key_required is None else key_required,
            **options,
        )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def _build_request(
        self, messages: Sequence[Message], params: dict, encode: Callable[[Attachment], str]
    ) -> tuple[str, dict]:
        body = dict(params)
        if self._is_openai and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        body["model"] = self.model
        body["messages"] = [_message(message, encode) for message in messages]
        return "/chat/completions", body

    def _read_response(self, data: dict) -> dict:
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage") or {}
        refusal = message.get("refusal")
        reason = _STOP_REASONS.get(choice.get("finish_reason"), "other")
        return {
            "text": message.get("content") or refusal or "",
            "model": data["model"],
            "fingerprint": data.get("system_fingerprint"),
            "stop_reason": "refusal" if refusal else reason,
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
        }

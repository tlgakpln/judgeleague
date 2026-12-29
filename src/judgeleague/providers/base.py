"""Provider protocol and the shared HTTP client with retries and caching."""

import asyncio
import math
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Protocol, cast
from urllib.parse import urlsplit

import httpx

from judgeleague.core.cache import Cache
from judgeleague.core.types import Attachment, Completion, Message
from judgeleague.providers.files import digest_attachment, encode_attachment
from judgeleague.providers.runtime import LoopState

_MAX_RETRY_AFTER = 60.0
_RETRY_DELAY = re.compile(r'"retryDelay":\s*"(\d{1,6}(?:\.\d+)?)s"')


class Provider(Protocol):
    """What the rest of judgeleague needs from a model API."""

    model: str

    @property
    def id(self) -> str:
        """Stable "kind:model" name, used as judge_id."""

    async def complete(
        self, messages: Sequence[Message], *, repeat: int = 0, **params: object
    ) -> Completion:
        """Answer a conversation."""

    async def aclose(self) -> None:
        """Release network resources."""


class ProviderError(Exception):
    """A request to a provider failed."""

    def __init__(
        self,
        provider: str,
        message: str,
        status: int | None = None,
        request_id: str | None = None,
    ) -> None:
        self.provider = provider
        self.message = message
        self.status = status
        self.request_id = request_id
        text = f"{provider}: {message}"
        if status is not None:
            text += f" (status {status})"
        if request_id:
            text += f" [request id {request_id}]"
        super().__init__(text)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError):
            return None
    return None if math.isnan(seconds) else max(seconds, 0.0)


def _backoff(attempt: int) -> float:
    return min(8.0, max(0.5, 0.5 * 2**attempt * random.uniform(0.75, 1.25)))


def _error_message(response: httpx.Response) -> str | None:
    try:
        error = response.json()["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError):
        return None


class HTTPProvider:
    """Base class: subclasses describe the request and read the response.

    price is (input, output) in USD per million tokens. clock and sleep exist for tests and
    must agree with each other.
    """

    kind: str
    _request_id_header: str
    _api_version: str | None = None

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str | None,
        key_env: str | None,
        key_required: bool = True,
        timeout: float = 180.0,  # a local model can need over a minute to load
        max_retries: int = 2,
        cache: Cache | None = None,
        price: tuple[float, float] | None = None,
        max_concurrency: int = 8,
        requests_per_minute: float | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if requests_per_minute is not None and not 0 < requests_per_minute < math.inf:
            raise ValueError("requests_per_minute must be a number above 0")
        if price is not None:
            price = cast(tuple[float, float], tuple(price))
            if len(price) != 2 or not all(0 <= usd < math.inf for usd in price):
                raise ValueError("price must be (input, output) in USD per million tokens")
        self.model = model
        self.base_url = base_url.rstrip("/")
        key = (api_key or (os.environ.get(key_env) if key_env else None) or "").strip()
        source = f"the {key_env} environment variable" if key_env else "api_key_env"
        if not key and key_required:
            raise ProviderError(self.id, f"missing API key; pass api_key or set {source}")
        # A malformed header value would be quoted, key and all, in the HTTP library's error.
        if not (key.isascii() and (not key or key.isprintable())):
            raise ProviderError(self.id, "the API key contains characters not allowed in it")
        self._api_key = key
        self._timeout = timeout
        self._max_retries = max_retries
        self._cache = cache
        self._price = price
        self._max_concurrency = max_concurrency
        self._interval = 60 / requests_per_minute if requests_per_minute else 0.0
        self._client = client
        self._states: dict[asyncio.AbstractEventLoop, LoopState] = {}
        self._sleep = sleep
        self._clock = clock

    @property
    def id(self) -> str:
        """Stable "kind:model" name, used as judge_id."""
        return f"{self.kind}:{self.model}"

    async def complete(
        self, messages: Sequence[Message], *, repeat: int = 0, **params: object
    ) -> Completion:
        """Answer a conversation, from the cache when this exact repeat is stored.

        With a cache, identical calls running at the same time share one request.
        """
        digests: dict[str, str] = {}

        def digest(attachment: Attachment) -> str:
            digests[attachment.uri] = digest_attachment(attachment)
            return f"sha256:{digests[attachment.uri]}"

        # This body names files by digest; the base64 one is built only when it is sent.
        path, body = self._build_request(messages, params, digest)
        url = self.base_url + path

        def final_body() -> dict:
            if not digests:
                return body
            return self._build_request(
                messages, params, lambda a: encode_attachment(a, digests[a.uri])
            )[1]

        if not self._cache:
            state = await self._loop_state()
            return self._priced(await self._send(state, url, final_body))
        key = self._cache.key(self._describe_request(url, body, messages, repeat))
        if stored := self._cache.get(key):
            return self._priced(stored, cached=True)

        async def fetch() -> Completion:
            completion = await self._send(state, url, final_body)
            cast(Cache, self._cache).put(key, completion)  # there is one, or we returned above
            return completion

        state = await self._loop_state()
        completion, shared = await state.share(key, fetch)
        return self._priced(completion, cached=shared)

    async def aclose(self) -> None:
        """Close this event loop's HTTP client unless the caller supplied it."""
        if state := self._states.pop(asyncio.get_running_loop(), None):
            await state.aclose()

    async def _loop_state(self) -> LoopState:
        loop = asyncio.get_running_loop()
        if state := self._states.get(loop):
            return state
        for old in [other for other in list(self._states) if other.is_closed()]:
            self._states.pop(old, None)
        state = LoopState(
            self._client, self._max_concurrency, self._clock, self._sleep, self._interval
        )
        self._states[loop] = state
        await state.open()
        return state

    def _describe_request(
        self, url: str, body: dict, messages: Sequence[Message], repeat: int
    ) -> dict:
        parts = [p for m in messages if not isinstance(m.content, str) for p in m.content]
        files = [p.attachment for p in parts if p.type != "text"]
        address = urlsplit(url)
        return {
            "url": address._replace(netloc=address.netloc.rpartition("@")[2]).geturl(),
            "api_version": self._api_version,
            "body": dict(sorted(body.items())),
            "repeat": repeat,
            # A new digest for the same URL means that the remote file has changed.
            "remote_files": [file.sha256 for file in files if file.is_remote],
        }

    def _priced(self, completion: Completion, cached: bool = False) -> Completion:
        tokens = (completion.input_tokens, completion.output_tokens)
        cost = None
        if cached:
            cost = 0.0
        elif self._price and None not in tokens:
            counts = cast(tuple[int, int], tokens)  # no None among them
            cost = sum(n * usd for n, usd in zip(counts, self._price, strict=True)) / 1_000_000
        return completion.model_copy(update={"cached": cached, "cost_usd": cost})

    def _build_request(
        self, messages: Sequence[Message], params: dict, encode: Callable[[Attachment], str]
    ) -> tuple[str, dict]:
        """Return the URL path and the body, with encode() supplying the data of local files."""
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def _read_response(self, data: dict) -> dict:
        raise NotImplementedError

    def _fail(self, message: str, response: httpx.Response | None = None) -> ProviderError:
        if self._api_key:
            message = message.replace(self._api_key, "***")
        status = request_id = None
        if response is not None:
            status = response.status_code
            request_id = response.headers.get(self._request_id_header)
        return ProviderError(self.id, message[:300], status, request_id)

    async def _send(self, state: LoopState, url: str, final_body: Callable[[], dict]) -> Completion:
        for attempt in range(self._max_retries + 1):
            last = attempt == self._max_retries
            try:
                async with state.slot():
                    body = final_body()
                    start = time.perf_counter()
                    response = await state.client.post(
                        url, json=body, headers=self._headers(), timeout=self._timeout
                    )
                    latency_ms = (time.perf_counter() - start) * 1000
            except httpx.RequestError as error:
                if last or not isinstance(error, httpx.TransportError):
                    # Only the class name: the text may quote request headers.
                    raise self._fail(f"request failed: {type(error).__name__}") from None
                await self._sleep(_backoff(attempt))
                continue
            if response.is_success:
                return self._parse(response, latency_ms)
            status = response.status_code
            retry = {"true": True, "false": False}.get(
                response.headers.get("x-should-retry"),
                status in (408, 409, 429) or status >= 500,
            )
            requested = _retry_after(response.headers.get("retry-after"))
            if requested is None and (hint := _RETRY_DELAY.search(response.text)):
                requested = float(hint[1])  # Gemini names the wait in the body
            too_long = requested is not None and requested > _MAX_RETRY_AFTER
            delay = _backoff(attempt) if requested is None else requested
            overloaded = status == 429 or (status in (503, 529) and requested is not None)
            if overloaded and not too_long:
                state.pause(delay)
            if last or not retry or too_long:
                raise self._fail(_error_message(response) or "request failed", response)
            if not overloaded:
                await self._sleep(delay)
        raise ValueError("max_retries must not be negative")

    def _parse(self, response: httpx.Response, latency_ms: float) -> Completion:
        try:
            fields = self._read_response(response.json())
            return Completion(**fields, latency_ms=latency_ms)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            message = _error_message(response) or "unexpected response body"
            raise self._fail(message, response) from None

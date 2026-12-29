"""What a provider keeps per event loop: HTTP client, request slots, shared pause, open calls."""

import asyncio
import random
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager

import httpx

from judgeleague.core.types import Completion

_RESTART_SPREAD = 1.0  # seconds over which paused requests start again


async def _keep_open(client: httpx.AsyncClient) -> AsyncGenerator[None]:
    try:
        yield
    finally:
        await client.aclose()


class _Call:
    """One request in flight and the callers waiting for it, the paying one first."""

    def __init__(self) -> None:
        self.waiters: list[object] = []
        self.task: asyncio.Task[Completion]


class LoopState:
    """Everything here is bound to one event loop and must not be used from another."""

    def __init__(
        self,
        client: httpx.AsyncClient | None,
        max_concurrency: int,
        clock: Callable[[], float],
        sleep: Callable[[float], Awaitable[object]],
        interval: float = 0.0,
    ) -> None:
        self._lifetime = None
        if client is None:
            # The slots limit connections; a second limit here would queue inside the timed part.
            limits = httpx.Limits(max_connections=None, max_keepalive_connections=max_concurrency)
            client = httpx.AsyncClient(limits=limits)
            self._lifetime = _keep_open(client)
        self.client = client
        self._slots = asyncio.Semaphore(max_concurrency)
        self._clock = clock
        self._sleep = sleep
        self._resume_at = float("-inf")
        self._interval = interval  # seconds between two request starts
        self._next_start = float("-inf")
        self._calls: dict[str, _Call] = {}

    async def open(self) -> None:
        """Tie the owned client to the loop: asyncio.run() closes started async generators."""
        if self._lifetime:
            await anext(self._lifetime)

    async def aclose(self) -> None:
        """Close the client if it is ours."""
        if self._lifetime:
            await self._lifetime.aclose()

    def pause(self, seconds: float) -> None:
        """Hold back every request of this loop; a longer pause already running stays."""
        self._resume_at = max(self._resume_at, self._clock() + seconds)

    @asynccontextmanager
    async def slot(self) -> AsyncGenerator[None]:
        """Wait out a pause, then for a free slot and turn; no slot is held while sleeping."""
        while True:
            while (wait := self._resume_at - self._clock()) > 0:
                await self._sleep(wait + random.uniform(0, _RESTART_SPREAD))
            while (wait := self._next_start - self._clock()) > 0:
                await self._sleep(wait)
            async with self._slots:
                # A pause may have begun while this request was queueing.
                now = self._clock()
                if max(self._resume_at, self._next_start) <= now:
                    self._next_start = now + self._interval
                    yield
                    return

    async def share(
        self, key: str, fetch: Callable[[], Coroutine[object, object, Completion]]
    ) -> tuple[Completion, bool]:
        """Join the call running under this key or start it; also tell whether someone else pays.

        The caller that started the call pays; if it is cancelled, the next one in line does.
        """
        call = self._calls.get(key)
        if call is None:
            call = self._calls[key] = _Call()
            call.task = asyncio.create_task(self._run(key, call, fetch))
            # Mark an error as seen even if every waiter is cancelled at that very moment.
            call.task.add_done_callback(lambda task: task.cancelled() or task.exception())
        me = object()
        call.waiters.append(me)
        try:
            await asyncio.wait([call.task])  # unlike awaiting the task, never cancels it
        except asyncio.CancelledError:
            call.waiters.remove(me)
            if not call.waiters:
                self._forget(key, call)
                call.task.cancel()
            raise
        return call.task.result(), call.waiters[0] is not me

    async def _run(self, key: str, call: _Call, fetch: Callable) -> Completion:
        try:
            return await fetch()
        finally:
            self._forget(key, call)

    def _forget(self, key: str, call: _Call) -> None:
        if self._calls.get(key) is call:
            del self._calls[key]

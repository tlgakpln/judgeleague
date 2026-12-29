"""Tests for event loops, shared requests, concurrency limits and the shared pause."""

import asyncio
import gc
import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from judgeleague.core.cache import Cache
from judgeleague.core.types import Message
from judgeleague.providers.base import ProviderError
from judgeleague.providers.openai_compat import OpenAICompatible

_ASK = [Message(role="user", content="hi")]


class _Server:
    """Answers after release() is set, counting requests and how many run at once."""

    def __init__(self, data, now=lambda: 0.0):
        self.data = data
        self.now = now
        self.replies = []
        self.started = []
        self.running = self.peak = self.cancelled = 0
        self.gate = asyncio.Event()

    async def handle(self, request):
        self.started.append(self.now())
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.running -= 1
        return self.replies.pop(0) if self.replies else httpx.Response(200, json=self.data)

    def provider(self, **options):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
        return OpenAICompatible("m", api_key="fake", client=client, **options)


async def _settle():
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.fixture
def server(recorded):
    return _Server(recorded("openai_chat"))


@pytest.fixture
def local_url(recorded):
    reply = json.dumps(recorded("openai_chat")).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keeps connections open, as real servers do

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        http.daemon_threads = True
        threading.Thread(target=http.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{http.server_port}/v1"
        http.shutdown()


def test_one_provider_across_event_loops(local_url):
    provider = OpenAICompatible("m", base_url=local_url)
    clients = []

    async def ask_twice():
        await asyncio.gather(provider.complete(_ASK), provider.complete(_ASK))
        clients.extend(state.client for state in provider._states.values())

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an unclosed connection would warn
        for _ in range(3):
            asyncio.run(ask_twice())
        gc.collect()
    assert len(clients) == len(set(clients)) == 3
    assert all(client.is_closed for client in clients)
    assert len(provider._states) == 1


def test_aclose_leaves_the_callers_client_open(server):
    async def run():
        server.gate.set()
        provider = server.provider()
        await provider.complete(_ASK)
        await provider.aclose()
        await provider.complete(_ASK)
        assert not provider._client.is_closed

    asyncio.run(run())


def test_identical_requests_share_one_call_only_with_a_cache(server, tmp_path):
    async def run(**options):
        provider = server.provider(price=(1, 1), **options)
        before = len(server.started)
        tasks = [asyncio.create_task(provider.complete(_ASK, repeat=i // 10)) for i in range(20)]
        await _settle()
        server.gate.set()
        return await asyncio.gather(*tasks), len(server.started) - before

    results, calls = asyncio.run(run(cache=Cache(tmp_path)))
    assert calls == 2
    assert [i for i, r in enumerate(results) if not r.cached] == [0, 10]
    assert all((r.cost_usd == 0) == r.cached for r in results)
    server.gate = asyncio.Event()
    results, calls = asyncio.run(run())
    assert calls == 20
    assert not any(r.cached for r in results)


def test_cancelled_waiters_do_not_disturb_the_others(server, tmp_path):
    async def run():
        provider = server.provider(cache=Cache(tmp_path))
        tasks = [asyncio.create_task(provider.complete(_ASK)) for _ in range(3)]
        await _settle()
        tasks[0].cancel()
        await _settle()
        server.gate.set()
        return await asyncio.gather(*tasks, return_exceptions=True)

    first, second, third = asyncio.run(run())
    assert isinstance(first, asyncio.CancelledError)
    # The next in line takes over the cost.
    assert (second.cached, third.cached, len(server.started)) == (False, True, 1)


def test_request_is_cancelled_with_its_last_waiter(server, tmp_path):
    async def run():
        provider = server.provider(cache=Cache(tmp_path))
        tasks = [asyncio.create_task(provider.complete(_ASK)) for _ in range(2)]
        await _settle()
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)
        later = asyncio.create_task(provider.complete(_ASK))  # must not join the dying call
        await _settle()
        assert (server.cancelled, server.running) == (1, 1)
        server.gate.set()
        assert not (await later).cached

    asyncio.run(run())


def test_error_reaches_every_waiter_and_is_forgotten(server, tmp_path):
    async def run():
        server.gate.set()
        server.replies = [httpx.Response(400, json={"error": "bad"})]
        provider = server.provider(cache=Cache(tmp_path))
        calls = [provider.complete(_ASK) for _ in range(3)]
        errors = await asyncio.gather(*calls, return_exceptions=True)
        assert all(isinstance(error, ProviderError) for error in errors)
        assert len(server.started) == 1
        assert (await provider.complete(_ASK)).text == "Merhaba!"

    asyncio.run(run())


def test_concurrency_limit(server):
    async def run():
        provider = server.provider(max_concurrency=3)
        tasks = [asyncio.create_task(provider.complete(_ASK)) for _ in range(10)]
        await _settle()
        assert server.running == 3
        server.gate.set()
        await asyncio.gather(*tasks)

    asyncio.run(run())
    assert (server.peak, len(server.started)) == (3, 10)


class _Time:
    """A clock that jumps to the next wake-up when nothing else can run."""

    def __init__(self):
        self.now = 0.0
        self.sleepers = []

    async def sleep(self, seconds):
        woken = asyncio.Event()
        self.sleepers.append((self.now + seconds, woken))
        await woken.wait()

    async def run(self, *calls):
        work = asyncio.gather(*calls)
        while not work.done():
            await _settle()
            if self.sleepers:
                self.sleepers.sort(key=lambda sleeper: sleeper[0])
                self.now, woken = self.sleepers.pop(0)
                woken.set()
        return await work


@pytest.mark.parametrize(
    ("status", "headers", "pause"),
    [(429, {"retry-after": "7"}, 7), (429, {}, 0.5), (503, {"retry-after": "7"}, 7),
     (529, {"retry-after": "7"}, 7)],
)  # fmt: skip
def test_all_requests_wait_for_the_same_pause(server, status, headers, pause):
    time = _Time()
    server.now = lambda: time.now

    async def run():
        server.gate.set()
        server.replies = [httpx.Response(status, headers=headers, json={"error": "busy"})]
        provider = server.provider(max_concurrency=1, sleep=time.sleep, clock=server.now)
        return await time.run(*(provider.complete(_ASK) for _ in range(6)))

    results = asyncio.run(run())
    refused, *retried = server.started
    assert (refused, len(retried)) == (0, 6)
    assert all(pause <= at <= pause + 2 for at in retried)
    assert len(set(retried)) == 6  # spread out
    assert all(result.latency_ms < 5000 for result in results)


def test_backoff_does_not_hold_a_slot(server):
    time = _Time()
    server.now = lambda: time.now

    async def run():
        server.gate.set()
        server.replies = [httpx.Response(500)]
        provider = server.provider(max_concurrency=1, sleep=time.sleep, clock=server.now)
        await time.run(provider.complete(_ASK), provider.complete(_ASK))

    asyncio.run(run())
    assert server.started[:2] == [0, 0]
    assert server.started[2] >= 0.5


def test_requests_per_minute_spreads_the_starts(server):
    time = _Time()
    server.now = lambda: time.now

    async def run():
        server.gate.set()
        provider = server.provider(requests_per_minute=15, sleep=time.sleep, clock=server.now)
        await time.run(*(provider.complete(_ASK, repeat=n) for n in range(4)))

    asyncio.run(run())
    assert server.started == [0, 4, 8, 12]


def test_the_wait_named_in_a_gemini_error_is_used(server):
    time = _Time()
    server.now = lambda: time.now

    async def run():
        server.gate.set()
        details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "31s"}]
        server.replies = [httpx.Response(429, json={"error": {"details": details}})]
        provider = server.provider(sleep=time.sleep, clock=server.now)
        await time.run(provider.complete(_ASK))

    asyncio.run(run())
    assert 31 <= server.started[1] <= 32

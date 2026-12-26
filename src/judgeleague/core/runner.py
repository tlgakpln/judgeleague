"""Call the app on test cases: a worker pool, timeouts, errors kept as samples; no metrics."""

import asyncio
import contextvars
import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import cast

from judgeleague.core.types import Sample, Step, TestCase, ToolCall

App = Callable[[TestCase], object]
_KEYS = (
    "output",
    "retrieved_contexts",
    "steps",
    "tool_calls",
    "metadata",
    "attachments",
    "cost_usd",
    "latency_ms",
)
_ERROR_LIMIT = 500
_REPEAT: contextvars.ContextVar[int] = contextvars.ContextVar("judgeleague_repeat", default=0)


def current_repeat() -> int:
    """Which repeat of its case the app is answering; pass it to a provider that has a cache."""
    return _REPEAT.get()


def _fields(result: object) -> dict:
    """Sample fields from what the app returned."""
    if isinstance(result, str):
        return {"output": result}
    if not isinstance(result, Mapping):
        raise TypeError(f"the app returned {type(result).__name__}, not a str or dict")
    if unknown := [str(key) for key in result if key not in _KEYS]:
        raise ValueError(f"unknown keys from the app: {', '.join(unknown)}; known: {_KEYS}")
    if "output" not in result:
        raise ValueError("the app returned a dict without 'output'")
    fields = dict(result)
    calls = fields.pop("tool_calls", None)
    if calls is not None:
        if fields.get("steps") is not None:
            raise ValueError("give either steps or tool_calls, not both")
        calls = [c if isinstance(c, ToolCall) else ToolCall.model_validate(c) for c in calls]
        fields["steps"] = [Step.from_tool_call(call) for call in calls]
    return fields


async def _in_thread(app: App, case: TestCase) -> object:
    """Run a sync app in a daemon thread of its own: a hung call blocks no later one, nor exit."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    context = contextvars.copy_context()

    def settle(method: str, value: object) -> None:
        if not future.done():
            getattr(future, method)(value)

    def work() -> None:
        try:
            outcome = "set_result", context.run(app, case)
        except StopIteration:  # a future cannot carry it
            outcome = "set_exception", RuntimeError("the app raised StopIteration")
        except BaseException as error:  # KeyboardInterrupt must reach the caller
            outcome = "set_exception", error
        try:
            loop.call_soon_threadsafe(settle, *outcome)
        except RuntimeError:  # the loop is closed: the call was abandoned
            pass

    threading.Thread(target=work, daemon=True).start()
    return await future


async def _invoke(app: App, case: TestCase) -> object:
    if inspect.iscoroutinefunction(app) or inspect.iscoroutinefunction(type(app).__call__):
        return await cast(Awaitable[object], app(case))  # a coroutine function
    result = await _in_thread(app, case)
    return await result if inspect.isawaitable(result) else result


async def call_app(app: App, case: TestCase, run_idx: int, timeout: float | None) -> Sample:
    """One app call as a sample; an exception or a timeout becomes Sample.error."""
    token = _REPEAT.set(run_idx)
    start = time.perf_counter()
    limit = asyncio.timeout(timeout)
    try:
        async with limit:
            # A copy, so that an app that edits its input cannot change what is judged.
            result = await _invoke(app, case.model_copy(deep=True))
        fields = _fields(result)
        fields.setdefault("latency_ms", (time.perf_counter() - start) * 1000)
        return Sample(test_case_id=case.id, run_idx=run_idx, **fields)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if limit.expired():
            message = f"TimeoutError: the app did not answer within {timeout:g} s"
        return Sample(
            test_case_id=case.id,
            run_idx=run_idx,
            error=message[:_ERROR_LIMIT],
            latency_ms=(time.perf_counter() - start) * 1000,
        )
    finally:
        _REPEAT.reset(token)


async def run_app(
    app: App,
    jobs: Sequence[tuple[TestCase, int]],
    on_sample: Callable[[TestCase, Sample], Awaitable[None]],
    *,
    concurrency: int = 8,
    timeout: float | None = None,
    stop: Callable[[], bool] = lambda: False,
) -> bool:
    """Call the app for every (case, run_idx) job and hand each sample to on_sample.

    At most `concurrency` jobs are in progress, on_sample included. Return False if stop()
    ended the work before every job was started. Any error from on_sample ends everything.
    """
    queue = iter(jobs)
    stopped = False

    async def worker() -> None:
        nonlocal stopped
        for case, run_idx in queue:  # the iterator is shared by all workers
            if stop():
                stopped = True
                return
            await on_sample(case, await call_app(app, case, run_idx, timeout))

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(jobs)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return not stopped

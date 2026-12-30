"""Call the app on test cases: a worker pool, timeouts, errors kept as samples; no metrics."""

import asyncio
import contextvars
import hashlib
import inspect
import os
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import cast

from judgeleague.core.types import Attachment, Sample, Step, TestCase, ToolCall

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


def _output_files(sample: Sample) -> list[Attachment]:
    """The local files a sample names, in its own attachments and in those of its steps."""
    files = [*sample.attachments, *(a for step in sample.steps or () for a in step.attachments)]
    return [a for a in files if not a.is_remote]


def _input_files(case: TestCase) -> list[Attachment]:
    messages = [] if isinstance(case.input, str) else case.input
    parts = [p for m in messages if not isinstance(m.content, str) for p in m.content]
    return [*case.attachments, *(p.attachment for p in parts if p.type != "text")]


def _path(attachment: Attachment) -> str:
    return os.path.normcase(os.path.abspath(attachment.uri))


def shared_file_notice(pairs: Iterable[tuple[TestCase, Sample]]) -> str | None:
    """What to tell the user if two samples name one file as their output; None if none do."""
    owners: dict[str, list[str]] = {}  # path -> the case of every sample that names it
    names: dict[str, str] = {}
    for case, sample in pairs:
        given = {_path(a) for a in _input_files(case)}  # handing an input file back is fine
        for path, uri in {_path(a): a.uri for a in _output_files(sample)}.items():
            if path not in given:
                owners.setdefault(path, []).append(case.id)
                names.setdefault(path, uri)
    shared = [path for path, found in owners.items() if len(found) > 1]
    if not shared:
        return None
    first, others = owners[shared[0]], len(shared) - 1
    more = f" (and {others} more such file(s))" if others else ""
    return (
        f"{len(first)} outputs of {len(set(first))} case(s) name the same file "
        f"{names[shared[0]]}{more}. A file that is written again holds only the last content, "
        "so an output can be scored on the file of another one. Give every output its own file "
        "name, unless the app returns a fixed file on purpose."
    )


def _record_digests(files: list[Attachment]) -> None:
    for attachment in files:
        try:
            with open(attachment.uri, "rb") as file:
                attachment.sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        except (OSError, ValueError):  # no digest: whoever reads the file reports it
            pass


async def _pin_attachments(sample: Sample) -> None:
    """Note what each local file holds now; a judge reads it later and refuses a changed one."""
    if unpinned := [a for a in _output_files(sample) if not a.sha256]:
        await asyncio.to_thread(_record_digests, unpinned)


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
        sample = Sample(test_case_id=case.id, run_idx=run_idx, **fields)
        await _pin_attachments(sample)  # after latency_ms is taken: not the app's time
        return sample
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

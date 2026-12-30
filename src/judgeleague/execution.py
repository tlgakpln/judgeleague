"""One run: call, score, store sample by sample, stop at the cost limit, resume, eval.lock."""

import asyncio
import concurrent.futures
import contextvars
import secrets
import threading
import warnings
from collections.abc import Callable, Coroutine, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar, cast

from judgeleague.canary import run_canary
from judgeleague.core.lockfile import config_hash, diff_locks, merge_locks, read_lock, write_lock
from judgeleague.core.runner import App, run_app, shared_file_notice
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.metrics.base import Metric
from judgeleague.scoring import Ledger, as_score, score_one, snapshot, watch
from judgeleague.store import Store

Progress = Callable[[int, int, float | None], object]
_T = TypeVar("_T")


class BudgetExceededError(Exception):
    """The cost limit was reached; `run` holds what was finished and is stored as unfinished."""

    def __init__(self, run: Run, spent: float, limit: float, stored: bool) -> None:
        self.run, self.run_id, self.spent, self.limit = run, run.id, spent, limit
        then = (
            f"run {run.id!r} is stored unfinished; continue with resume={run.id!r} and a higher "
            "max_cost_usd"
            if stored
            else "it was not stored (store=None), so it cannot be resumed"
        )
        super().__init__(f"cost limit ${limit:g} reached (spent ${spent:.4f}); {then}")


def _new_run(lock: dict, name: str | None) -> Run:
    return Run(
        id=f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}",
        name=name,
        config_hash=config_hash(lock),
        lock=lock,
        complete=False,
        judge_calls=0,
        judge_input_tokens=0,
        judge_output_tokens=0,
        judge_cost_usd=0.0,
    )


def _stored_run(store: Store | None, resume: str, lock: dict) -> Run:
    """The run to continue, if it was made with this configuration."""
    if store is None:
        raise ValueError("resume needs a store")
    try:
        run = store.get_run(resume)
    except KeyError:
        raise ValueError(f"there is no run {resume!r} in {store.path}") from None
    changes: list[str] = []
    if "dataset" not in run.lock:
        changes = ["the stored run was not made by evaluate()"]
    else:
        drift, other = diff_locks(
            run.lock | {"judgeleague": lock["judgeleague"], "canary": {}}, lock
        )
        changes = drift + other
    if changes:
        raise ValueError(f"cannot resume run {resume!r}: {'; '.join(changes)}")
    return run


async def execute(
    cases: list[TestCase],
    app: App,
    metrics: Sequence[Metric],
    *,
    repeats: int,
    name: str | None,
    concurrency: int,
    timeout: float | None,
    store: Store | None,
    resume: str | None,
    max_cost_usd: float | None,
    on_progress: Progress | None,
    canary: bool,
    verdicts: dict | None = None,
    earlier: float = 0.0,
) -> Run:
    """Everything up to eval.lock: the returned run has every sample but is not marked complete.

    verdicts are canary results to reuse; earlier is money already spent against the limit.
    """
    lock = snapshot(cases, metrics, repeats)
    if resume is None:
        run = _new_run(lock, name)
        if store:
            store.save_run(run.model_copy(update={"cases": cases}))
    else:
        run = _stored_run(store, resume, lock)
        if run.complete:
            return run
    run.cases = cases
    order = {case.id: i for i, case in enumerate(cases)}
    found: dict[tuple[str, int], tuple[Sample, list[Score]]] = {
        (s.test_case_id, s.run_idx): (s, []) for s in run.samples
    }
    by_id = {sample.id: scores for sample, scores in found.values()}
    for score in run.scores:
        by_id[score.sample_id].append(score)
    jobs = [
        (case, i) for case in cases for i in range(repeats) if (case.id, i) not in found
    ]  # fmt: skip
    total = len(cases) * repeats
    ledger = Ledger(run, earlier)
    failures: list = []
    watched = watch(metrics, failures)
    # One thread for all writes: they wait for the disk, the event loop does not.
    writer = concurrent.futures.ThreadPoolExecutor(1)

    def header() -> Run:
        """The run's own fields, copied so that the writer thread sees them unchanging."""
        return run.model_copy(deep=True, update={"cases": [], "samples": [], "scores": []})

    def assemble() -> None:
        ordered = sorted(found, key=lambda key: (order[key[0]], key[1]))
        run.samples = [found[key][0] for key in ordered]
        run.scores = [score for key in ordered for score in found[key][1]]

    async def on_sample(case: TestCase, sample: Sample) -> None:
        ledger.add_sample(sample)
        results = await asyncio.gather(
            *(score_one(m, case, sample, ledger, sample.run_idx) for m in watched)
        )
        if failures:
            raise failures[0]
        scores: list[Score] = [
            as_score(result, metric, sample)
            for result, metric in zip(results, watched, strict=True)
        ]
        if store:
            position = order[case.id] * repeats + sample.run_idx
            await asyncio.get_running_loop().run_in_executor(
                writer, store.add_result, header(), position, sample, scores
            )
        found[case.id, sample.run_idx] = sample, scores
        if on_progress:
            on_progress(len(found), total, ledger.cost())

    def over_budget() -> bool:
        return max_cost_usd is not None and ledger.spent >= max_cost_usd

    try:
        if canary and not run.lock.get("canary"):
            if verdicts is not None:
                run.lock["canary"] = verdicts
            elif jobs and not over_budget():
                run.lock["canary"] = await run_canary(watched, ledger)
                if failures:
                    raise failures[0]
        finished = await run_app(
            app,
            jobs,
            on_sample,
            concurrency=concurrency,
            timeout=timeout,
            stop=over_budget,
        )
        assemble()
        if not finished:
            limit = cast(float, max_cost_usd)  # only a limit stops a run early
            raise BudgetExceededError(run, ledger.spent, limit, store is not None)
    except BaseException as error:
        writer.shutdown()
        if store:
            try:
                store.update_run(run)  # judge usage of work that was not finished
            except Exception as problem:
                warnings.warn(f"could not save run {run.id!r}: {problem}", stacklevel=2)
            if not isinstance(error, BudgetExceededError):
                warnings.warn(
                    f"run {run.id!r} is unfinished; continue it with resume={run.id!r}",
                    stacklevel=2,
                )
        raise
    finally:
        writer.shutdown()
    by_case_id = {case.id: case for case in cases}
    if notice := shared_file_notice((by_case_id[s.test_case_id], s) for s in run.samples):
        warnings.warn(f"run {run.id!r}: {notice}", stacklevel=2)
    return run


class LockFile:
    """The eval.lock file of one evaluation: compare each run with it, then write and warn."""

    def __init__(self, path: str | Path | None, update: bool) -> None:
        self.path, self.update = path, update
        self.old: dict | None = None
        self.changes: list[str] = []
        self.runs: list[Run] = []
        if path is not None:
            try:
                self.old = read_lock(path)
            except ValueError:
                if not update:
                    raise

    def compare(self, run: Run) -> None:
        """Record on a finished run how it differs from the file."""
        if self.old is not None:
            drift, other = diff_locks(self.old, run.lock)
            run.drift_warnings = drift
            self.changes += [c for c in drift + other if c not in self.changes]
        self.runs.append(run)

    def close(self, store: Store | None) -> None:
        """Write the file if it is new or to be updated, store the runs, warn once."""
        if self.path is not None and (self.old is None or self.update):
            write_lock(self.path, merge_locks([run.lock for run in self.runs]))
        for run in self.runs:
            run.complete = True
            if store:
                store.update_run(run)
        if self.changes:
            outcome = (
                f"{self.path} was updated" if self.update else "Pass update_lock=True to accept."
            )
            lines = "".join(f"\n- {change}" for change in self.changes)
            warnings.warn(f"this run differs from {self.path}:{lines}\n{outcome}", stacklevel=2)


def run_sync(start: Callable[[], Coroutine[object, object, _T]]) -> _T:
    """Run a coroutine to the end, in a thread of its own if a loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(start())
    outcome: concurrent.futures.Future = concurrent.futures.Future()
    running: list = []
    started = threading.Event()

    async def main() -> _T:
        running.extend((asyncio.get_running_loop(), asyncio.current_task()))
        started.set()
        return await start()

    def work() -> None:
        try:
            outcome.set_result(asyncio.run(main()))
        except BaseException as error:
            outcome.set_exception(error)
            # Mark it as seen, or asyncio logs a KeyboardInterrupt a second time.
            if running and running[1].done() and not running[1].cancelled():
                running[1].exception()
        finally:
            started.set()

    thread = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True)
    thread.start()
    try:
        while thread.is_alive():
            thread.join(0.1)  # a plain join() cannot be interrupted everywhere
    except BaseException:  # Ctrl+C or a stopped notebook cell arrives here, not in the thread
        started.wait()
        if thread.is_alive():
            loop, task = running
            loop.call_soon_threadsafe(task.cancel)
            thread.join()
        raise
    return outcome.result()

"""evaluate(): app, metrics, store and eval.lock put together."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

from judgeleague.core.dataset import load_dataset
from judgeleague.core.runner import App
from judgeleague.core.types import Run, TestCase
from judgeleague.execution import BudgetExceededError, LockFile, Progress, execute, run_sync
from judgeleague.metrics.base import Metric
from judgeleague.metrics.judge import JudgeMetric
from judgeleague.store import Store

Dataset = str | Path | Iterable[TestCase]
_STORE = ".judgeleague/runs.db"
__all__ = [
    "BudgetExceededError",
    "aevaluate",
    "estimate",
    "evaluate",
    "evaluate_grid",
    "rejudge",
]


def _cases(dataset: Dataset) -> list[TestCase]:
    cases = load_dataset(dataset) if isinstance(dataset, str | Path) else list(dataset)
    if not cases:
        raise ValueError("the dataset has no test cases")
    if wrong := next((c for c in cases if not isinstance(c, TestCase)), None):
        raise ValueError(f"the dataset holds a {type(wrong).__name__}, not a TestCase")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("test case ids must be unique")
    return cases


def _metrics(metrics: Iterable[Metric], repeats: int) -> list[Metric]:
    metrics = list(metrics)
    if not metrics:
        raise ValueError("give at least one metric")
    names = [metric.name for metric in metrics]
    if len(set(names)) != len(names):
        raise ValueError(f"metric names must be unique: {names}")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    return metrics


def estimate(dataset: Dataset, metrics: Iterable[Metric], repeats: int = 1) -> dict[str, int]:
    """Calls an evaluation needs, without making any: {"app_calls": n, "judge_calls": m}.

    judge_calls is the least to expect when every app call succeeds and records what the
    metrics read (such as retrieved contexts): repair calls and the canary come on top, and
    cached answers cost nothing.
    """
    metrics = _metrics(metrics, repeats)
    cases = _cases(dataset)
    judged = sum(
        not (isinstance(metric, JudgeMetric) and metric.blocker(case))
        for metric in metrics
        if metric.judge_id is not None
        for case in cases
    )
    return {"app_calls": len(cases) * repeats, "judge_calls": judged * repeats}


def _preflight(
    app: App, metrics: Sequence[Metric], concurrency: int, max_cost_usd: float | None
) -> None:
    if not callable(app):
        raise ValueError("the app must be callable")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    # Building a provider given as text fails here if its key is missing.
    judges = [getattr(metric, "provider", None) for metric in metrics]
    if max_cost_usd is None:
        return
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be above 0")
    # Providers without a price attribute are trusted to report their cost themselves.
    unpriced = [p.id for p in judges if p is not None and getattr(p, "_price", ()) is None]
    if unpriced:
        raise ValueError(
            f"max_cost_usd needs a price for judge {', '.join(sorted(set(unpriced)))}; "
            "set price to [input, output] in USD per million tokens, or [0, 0] for a local model"
        )
    if all(p is None for p in judges) and not getattr(app, "priced", False):
        raise ValueError(
            "max_cost_usd cannot be enforced: no price is known; use prompt_app with a priced "
            "provider, or set app.priced = True if the app returns cost_usd"
        )


def _store(store: str | Path | Store | None) -> Store | None:
    return store if store is None or isinstance(store, Store) else Store(store)


async def _close(metrics: Sequence[Metric]) -> None:
    for metric in metrics:
        if aclose := getattr(metric, "aclose", None):
            await aclose()


async def aevaluate(
    dataset: Dataset,
    app: App,
    metrics: Iterable[Metric],
    *,
    repeats: int = 1,
    name: str | None = None,
    concurrency: int = 8,
    timeout: float | None = None,
    store: str | Path | Store | None = _STORE,
    lock: str | Path | None = "eval.lock",
    update_lock: bool = False,
    resume: str | None = None,
    max_cost_usd: float | None = None,
    on_progress: Progress | None = None,
    canary: bool = False,
) -> Run:
    """evaluate() for code that is already async."""
    metrics = _metrics(metrics, repeats)
    cases = _cases(dataset)
    _preflight(app, metrics, concurrency, max_cost_usd)
    lock_file = LockFile(lock, update_lock)
    store = _store(store)
    run = await execute(
        cases,
        app,
        metrics,
        repeats=repeats,
        name=name,
        concurrency=concurrency,
        timeout=timeout,
        store=store,
        resume=resume,
        max_cost_usd=max_cost_usd,
        on_progress=on_progress,
        canary=canary,
    )
    if not run.complete:  # a resumed run that was already complete is returned as it is
        lock_file.compare(run)
        lock_file.close(store)
    await _close(metrics)
    return run


async def _grid(
    dataset: Dataset,
    apps: Mapping[str, App],
    metrics: Iterable[Metric],
    *,
    repeats: int,
    name: str | None,
    store: str | Path | Store | None,
    lock: str | Path | None,
    update_lock: bool,
    max_cost_usd: float | None,
    on_progress: Progress | None,
    concurrency: int,
    timeout: float | None,
    canary: bool,
) -> dict[str, Run]:
    metrics = _metrics(metrics, repeats)
    cases = _cases(dataset)
    if not apps:
        raise ValueError("give at least one app")
    for app in apps.values():
        _preflight(app, metrics, concurrency, max_cost_usd)
    lock_file = LockFile(lock, update_lock)
    store = _store(store)
    size = len(cases) * repeats
    runs: dict[str, Run] = {}
    spent, verdicts = 0.0, None

    for index, (key, app) in enumerate(apps.items()):

        def progress(done: int, total: int, cost: float | None, offset: int = index * size):
            # `progress` is only passed on when there is an on_progress.
            cast(Progress, on_progress)(offset + done, len(apps) * total, cost)

        run = await execute(
            cases,
            app,
            metrics,
            repeats=repeats,
            name=key if name is None else f"{name}/{key}",
            concurrency=concurrency,
            timeout=timeout,
            store=store,
            resume=None,
            max_cost_usd=max_cost_usd,
            on_progress=progress if on_progress else None,
            canary=canary,
            verdicts=verdicts,
            earlier=spent,
        )
        spent += (run.judge_cost_usd or 0.0) + sum(s.cost_usd or 0.0 for s in run.samples)
        verdicts = run.lock.get("canary") or None
        lock_file.compare(run)
        # Complete at once: a later variant that fails must not leave this one unfinished.
        run.complete = True
        if store:
            store.update_run(run)
        runs[key] = run
    lock_file.close(store)
    await _close(metrics)
    return runs


def evaluate(
    dataset: Dataset,
    app: App,
    metrics: Iterable[Metric],
    *,
    repeats: int = 1,
    name: str | None = None,
    concurrency: int = 8,
    timeout: float | None = None,
    store: str | Path | Store | None = _STORE,
    lock: str | Path | None = "eval.lock",
    update_lock: bool = False,
    resume: str | None = None,
    max_cost_usd: float | None = None,
    on_progress: Progress | None = None,
    canary: bool = False,
) -> Run:
    """Run `app` on every case `repeats` times, score the answers and store the run.

    app is any callable (TestCase) -> str or dict, sync or async. At most `concurrency`
    samples are in progress. Every finished sample is stored at once; resume=<run id>
    continues an unfinished run. The first run writes eval.lock and later ones warn when
    they differ from it; only update_lock=True overwrites it. canary=True also asks each
    judge a few fixed questions, to notice a silently changed model.

    Run.config_hash identifies dataset content, metrics and repeats. It does not include
    the app's code, which cannot be hashed reliably.
    """
    return run_sync(
        lambda: aevaluate(
            dataset,
            app,
            metrics,
            repeats=repeats,
            name=name,
            concurrency=concurrency,
            timeout=timeout,
            store=store,
            lock=lock,
            update_lock=update_lock,
            resume=resume,
            max_cost_usd=max_cost_usd,
            on_progress=on_progress,
            canary=canary,
        )
    )


def evaluate_grid(
    dataset: Dataset,
    apps: Mapping[str, App],
    metrics: Iterable[Metric],
    *,
    repeats: int = 1,
    name: str | None = None,
    concurrency: int = 8,
    timeout: float | None = None,
    store: str | Path | Store | None = _STORE,
    lock: str | Path | None = "eval.lock",
    update_lock: bool = False,
    max_cost_usd: float | None = None,
    on_progress: Progress | None = None,
    canary: bool = False,
) -> dict[str, Run]:
    """evaluate() for several apps, one after another, sharing one eval.lock.

    Each run is named by its key. max_cost_usd covers the whole grid. An unfinished variant
    is continued with evaluate(..., resume=<its run id>).
    """
    return run_sync(
        lambda: _grid(
            dataset,
            apps,
            metrics,
            repeats=repeats,
            name=name,
            concurrency=concurrency,
            timeout=timeout,
            store=store,
            lock=lock,
            update_lock=update_lock,
            max_cost_usd=max_cost_usd,
            on_progress=on_progress,
            canary=canary,
        )
    )


def rejudge(run: Run, metrics: Iterable[Metric], **options) -> Run:
    """Score the stored inputs and outputs of a run with `metrics`, without calling the app.

    Samples keep their output, contexts, steps, latency and errors; a metric that lacks what
    it needs gives its own invalid reason. options: name, concurrency, store (default: not
    stored), max_cost_usd and on_progress, as in evaluate().
    """
    from judgeleague.rejudging import arejudge  # it uses this module

    return run_sync(lambda: arejudge(run, metrics, **options))

"""Score the stored inputs and outputs of a run again, without calling the app."""

from collections.abc import Iterable
from pathlib import Path

from judgeleague.core.runner import current_repeat
from judgeleague.core.types import Run, Sample, TestCase
from judgeleague.execution import Progress
from judgeleague.metrics.base import Metric
from judgeleague.pipeline import aevaluate
from judgeleague.store import Store

_HASHED = "judgeleague_hashed"  # set by baseline files, which keep no inputs or outputs


def _check(run: Run) -> None:
    if not run.cases or not run.samples:
        raise ValueError(f"run {run.id!r} has no stored cases and outputs to score again")
    if any(_HASHED in case.metadata for case in run.cases):
        raise ValueError("a baseline file holds no inputs or outputs and cannot be scored again")
    imported = run.lock.get("import")
    if imported and "output" not in imported["columns"]:
        raise ValueError("the imported file has no output column; there is nothing to score")


async def arejudge(
    run: Run,
    metrics: Iterable[Metric],
    *,
    name: str | None = None,
    concurrency: int = 8,
    store: str | Path | Store | None = None,
    max_cost_usd: float | None = None,
    on_progress: Progress | None = None,
) -> Run:
    """rejudge() for code that is already async."""
    _check(run)
    by_case: dict[str, list[Sample]] = {}
    for sample in sorted(run.samples, key=lambda s: s.run_idx):
        by_case.setdefault(sample.test_case_id, []).append(sample)

    async def stored(case: TestCase) -> dict:
        own, index = by_case.get(case.id, []), current_repeat()
        if index >= len(own) or own[index].error is not None:
            raise RuntimeError(own[index].error if index < len(own) else "no stored sample")
        sample = own[index]
        return {
            "output": sample.output,
            "retrieved_contexts": sample.retrieved_contexts,
            "steps": sample.steps,
            "metadata": sample.metadata,
            "attachments": sample.attachments,
        }

    repeats = max(len(own) for own in by_case.values())
    result = await aevaluate(
        run.cases,
        stored,
        metrics,
        repeats=repeats,
        name=name or run.name,
        concurrency=concurrency,
        store=None,
        lock=None,
        max_cost_usd=max_cost_usd,
        on_progress=on_progress,
    )
    # The stored samples replace the replayed ones, so ids, latency and errors stay as they were.
    original = {
        f"{case_id}:{index}": sample
        for case_id, own in by_case.items()
        for index, sample in enumerate(own)
    }
    result.samples = [original[s.id] for s in result.samples if s.id in original]
    result.scores = [
        score.model_copy(update={"sample_id": original[score.sample_id].id})
        for score in result.scores
        if score.sample_id in original
    ]
    result.lock["rejudged_from"] = run.id
    if imported := run.lock.get("import"):
        # Every sample was scored now, so a missing score is a missing score again.
        result.lock["import"] = imported | {"sparse": False}
    if store is not None:
        (store if isinstance(store, Store) else Store(store)).save_run(result)
    return result

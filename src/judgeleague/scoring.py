"""Judge one sample with every metric and keep account of judge calls, models and cost."""

import copy
import json
from collections.abc import Sequence
from typing import cast
from urllib.parse import urlsplit

from judgeleague.core.lockfile import LOCK_VERSION, dataset_hash
from judgeleague.core.types import Completion, MetricResult, Run, Sample, Score, TestCase
from judgeleague.metrics.base import Metric, invalid
from judgeleague.metrics.judge import JudgeMetric, track_judge_calls
from judgeleague.providers.base import Provider, ProviderError

_FATAL_STATUS = (401, 403, 404)  # wrong key, no access, unknown model: no later call can work
_RESULT_FIELDS = set(MetricResult.model_fields)


class _Watched:
    """A judge provider that notes the errors which must end the run.

    Metrics turn every exception into an invalid score, so they are caught on the way in.
    """

    def __init__(self, provider, failures: list[ProviderError]) -> None:
        self._provider, self._failures = provider, failures
        self.id, self.model = provider.id, getattr(provider, "model", None)
        self.base_url = getattr(provider, "base_url", None)

    async def complete(self, messages, **params) -> Completion:
        try:
            return await self._provider.complete(messages, **params)
        except ProviderError as error:
            if error.status in _FATAL_STATUS:
                self._failures.append(error)
            raise

    async def aclose(self) -> None:
        await self._provider.aclose()


def watch(metrics: Sequence[Metric], failures: list[ProviderError]) -> list[Metric]:
    """Copies of the judge metrics that report fatal errors into `failures`."""
    result = []
    for metric in metrics:
        if isinstance(metric, JudgeMetric):
            clone = copy.copy(metric)
            clone._provider = cast(Provider, _Watched(metric.provider, failures))  # same calls
            metric = clone
        result.append(metric)
    return result


def endpoint(provider: object) -> str | None:
    """The provider's base URL without user, password or query."""
    url = getattr(provider, "base_url", None)
    if url is None:
        return None
    parts = urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return parts._replace(netloc=host, query="", fragment="").geturl()


def snapshot(cases: Sequence[TestCase], metrics: Sequence[Metric], repeats: int) -> dict:
    """The lock of a run before any call: judge models are filled in as answers arrive."""
    from judgeleague import __version__

    described: dict = {}
    judges: dict = {}
    for metric in metrics:
        describe = getattr(metric, "describe", None)
        description = describe() if describe else {"kind": type(metric).__qualname__}
        # As it will read back from the file, so that nothing differs only by its Python type.
        described[metric.name] = json.loads(json.dumps({**description, "version": metric.version}))
        if metric.judge_id is not None:
            judges[metric.name] = {
                "provider": metric.judge_id,
                "base_url": endpoint(getattr(metric, "provider", None)),
                "models": [],
                "fingerprints": [],
            }
    return {
        "lock_version": LOCK_VERSION,
        "judgeleague": __version__,
        "dataset": {"cases": len(cases), "sha256": dataset_hash(cases)},
        "repeats": repeats,
        "metrics": described,
        "judges": judges,
        "canary": {},
    }


class Ledger:
    """Adds up what a run spends; `spent` is the known app and judge cost in USD."""

    def __init__(self, run: Run, earlier: float = 0.0) -> None:
        self.run = run
        self.spent = earlier + (run.judge_cost_usd or 0.0)
        self.spent += sum(sample.cost_usd or 0.0 for sample in run.samples)

    def add_sample(self, sample: Sample) -> None:
        self.spent += sample.cost_usd or 0.0

    def add_calls(self, calls: Sequence[Completion], metric: str | None = None) -> None:
        """Count judge calls and note which models answered; an unknown amount stays None."""
        run = self.run
        run.judge_calls = cast(int, run.judge_calls) + len(calls)  # 0 in a new run
        self.spent += sum(call.cost_usd or 0.0 for call in calls)
        for field, name in (
            ("judge_input_tokens", "input_tokens"),
            ("judge_output_tokens", "output_tokens"),
            ("judge_cost_usd", "cost_usd"),
        ):
            values = [getattr(call, name) for call in calls]
            total = getattr(run, field)
            if total is not None:
                setattr(run, field, None if None in values else total + sum(values))
        judge = run.lock["judges"].get(metric)
        if judge:
            for key, name in (("models", "model"), ("fingerprints", "fingerprint")):
                seen = {getattr(call, name) for call in calls} - {None}
                judge[key] = sorted({*judge[key], *seen})

    def cost(self) -> float | None:
        """The cost so far, or None when a judge price is unknown."""
        return None if self.run.judge_cost_usd is None else self.spent


async def score_one(
    metric: Metric, case: TestCase, sample: Sample, ledger: Ledger, repeat: int
) -> MetricResult:
    """One metric on one sample; its judge calls are counted even if it is cancelled."""
    if sample.error is not None:
        return invalid(f"app call failed: {sample.error}")
    with track_judge_calls() as calls:
        try:
            result = await metric.score(case, sample, repeat=repeat)
            if not isinstance(result, MetricResult):
                return invalid(f"the metric returned {type(result).__name__}, not a MetricResult")
            return result
        except Exception as error:
            return invalid(f"{type(error).__name__}: {error}")
        finally:
            ledger.add_calls(calls, metric.name)


def as_score(result: MetricResult, metric: Metric, sample: Sample) -> Score:
    """Attach a metric result to its sample."""
    fields = result.model_dump(include=_RESULT_FIELDS)
    return Score(sample_id=sample.id, metric=metric.name, judge_id=metric.judge_id, **fields)

"""Test a metric: damage outputs it scored as good and count how often its score notices."""

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from judgeleague.core.report_types import MetricCheck, PerturbationResult
from judgeleague.core.types import MetricResult, Run, Sample
from judgeleague.metrics.base import Metric
from judgeleague.trust.collect import collect_scores, kinds_of, thresholds_for
from judgeleague.trust.perturb_data import CONTROLS, DEFAULT, EXPECTATIONS
from judgeleague.trust.perturbations import PERTURBATIONS, Original, damage
from judgeleague.trust.stats import mean_interval

MIN_FALL = 0.25  # a graded score that falls this much has noticed
FEW_ORIGINALS = 10
_EXAMPLES = 5


@dataclass
class _Plan:
    """The changed outputs one metric has to score."""

    metric: Metric
    threshold: float
    originals: list[Original]
    n_good: int
    expected: dict[str, bool]  # {perturbation: it must lower the score}
    assumed: bool
    jobs: list[tuple[int, str, Sample]]
    notes: list[str]


def _expectations(metric: Metric, names: Sequence[str] | None) -> tuple[dict, bool, list[str]]:
    kind = getattr(metric, "kind", None)
    table = EXPECTATIONS.get(cast(str, kind))  # None finds nothing
    if table is None and names is not None:  # for a rubric or custom metric the user knows
        return {name: name not in CONTROLS for name in names}, False, []
    lower, keep = table or DEFAULT
    expected = dict.fromkeys(lower, True) | dict.fromkeys(keep, False)
    notes = []
    if table is None:
        notes.append(
            f"what must lower this {kind or 'custom'} metric is not known: empty, wrong_case and "
            "injection are assumed, so they do not affect the verdict; name the perturbations "
            "that must lower it"
        )
    if table is not None and not expected:
        notes.append(
            f"no built-in damage tests {kind}: it needs no judge, so test it on your files"
        )
    if names is not None:
        if skipped := [name for name in names if name not in expected]:
            notes.append(f"no expectation for {kind}, so not tried: {', '.join(skipped)}")
        expected = {name: lower for name, lower in expected.items() if name in names}
    return expected, table is None, notes


def _verify(run: Run, metric: Metric) -> None:
    """The stored scores must come from this very metric, or the comparison means nothing."""
    judges = {s.judge_id for s in run.scores if s.metric == metric.name}
    if not judges:
        raise ValueError(f"run {run.id!r} has no scores of metric {metric.name!r}")
    stored = run.lock.get("metrics", {}).get(metric.name)
    now = None
    if stored is not None and (describe := getattr(metric, "describe", None)):
        now = json.loads(json.dumps({**describe(), "version": metric.version}))
    if judges != {metric.judge_id} or (now is not None and now != stored):
        raise ValueError(
            f"metric {metric.name!r} is not the one that scored run {run.id!r} (another judge, "
            "prompt or setting); score the run again first: judgeleague rejudge"
        )


def _plan(
    run: Run,
    metrics: Iterable[Metric],
    perturbations: Sequence[str] | None,
    n: int,
    seed: int,
    pass_threshold: float | Mapping[str, float] | None,
) -> list[_Plan]:
    from judgeleague.rejudging import _check  # sits above the trust layer

    metrics = list(metrics)
    if not metrics:
        raise ValueError("give at least one metric")
    if n < 1:
        raise ValueError("n must be at least 1")
    if unknown := sorted(set(perturbations or []) - set(PERTURBATIONS)):
        raise ValueError(f"unknown perturbations {unknown}; known: {', '.join(PERTURBATIONS)}")
    _check(run)
    for metric in metrics:
        _verify(run, metric)
    data = collect_scores(run)
    thresholds = thresholds_for(data, pass_threshold, kinds_of(run))
    cases = {case.id: case for case in run.cases}
    samples = {sample.id: sample for sample in run.samples}
    plans = []
    for metric in metrics:
        threshold = thresholds[metric.name]
        rng = np.random.default_rng(seed)
        good = []  # one output per case
        for case_id, scored in sorted(data[metric.name].items()):
            fine = [s for s in scored.samples if s.value is not None and s.value >= threshold]
            if fine and case_id in cases:
                pick = fine[rng.integers(len(fine))]
                score = cast(float, pick.value)  # `fine` holds valid scores only
                good.append(Original(cases[case_id], samples[pick.id], score))
        good = [good[i] for i in rng.permutation(len(good))]
        chosen = good[:n]
        expected, assumed, notes = _expectations(metric, perturbations)
        jobs = []
        for index, item in enumerate(chosen):
            others = good[index + 1 :] + good[:index]
            for name in expected:
                if (changed := damage(name, item, others, index, metric)) is not None:
                    jobs.append((index, name, changed))
        if not good:
            notes.insert(
                0,
                f"nothing to damage: no output was scored as good (at least {threshold:g})",
            )
        elif len(chosen) < FEW_ORIGINALS:
            notes.insert(0, f"only {len(chosen)} good output(s): the intervals are very wide")
        plans.append(_Plan(metric, threshold, chosen, len(good), expected, assumed, jobs, notes))
    return plans


def estimate_check(
    run: Run,
    metrics: Iterable[Metric],
    *,
    perturbations: Sequence[str] | None = None,
    n: int = 30,
    seed: int = 0,
    pass_threshold: float | Mapping[str, float] | None = None,
) -> int:
    """Judge calls check_metric() would make with these arguments, repair calls not counted."""
    plans = _plan(run, metrics, perturbations, n, seed, pass_threshold)
    return sum(len(p.jobs) for p in plans if p.metric.judge_id is not None)


def _preflight(metrics: Sequence[Metric], max_cost_usd: float | None) -> None:
    providers = [getattr(metric, "provider", None) for metric in metrics]
    if max_cost_usd is None:
        return
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be above 0")
    unpriced = {p.id for p in providers if p is not None and getattr(p, "_price", ()) is None}
    if unpriced:
        raise ValueError(f"max_cost_usd needs a price for judge {', '.join(sorted(unpriced))}")


async def _score(plans: list[_Plan], max_cost_usd: float | None, concurrency: int) -> tuple:
    """({(plan, output, perturbation): result}, one ledger per plan)."""
    from judgeleague.scoring import Ledger, score_one, watch  # sits above the trust layer

    failures: list = []
    watched = watch([p.metric for p in plans], failures)
    ledgers = [
        Ledger(
            Run(
                id="check",
                config_hash="check",
                lock={"judges": {}},
                judge_calls=0,
                judge_input_tokens=0,
                judge_output_tokens=0,
                judge_cost_usd=0.0,
            )
        )
        for _ in plans
    ]
    jobs = [(i, p, name, changed) for p, plan in enumerate(plans) for i, name, changed in plan.jobs]
    # Output by output, so that a cost limit leaves every kind of damage partly measured.
    queue = iter(sorted(jobs, key=lambda job: job[:2]))
    results: dict[tuple[int, int, str], MetricResult] = {}

    async def worker() -> None:
        for index, p, name, sample in queue:  # the iterator is shared by all workers
            if max_cost_usd is not None and sum(x.spent for x in ledgers) >= max_cost_usd:
                return
            case = plans[p].originals[index].case
            results[p, index, name] = await score_one(watched[p], case, sample, ledgers[p], 0)
            if failures:
                raise failures[0]

    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(jobs)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return results, ledgers


def _result(
    name: str, must_lower: bool, scored: list, threshold: float, alpha: float
) -> PerturbationResult:
    """scored: (original, result) of every changed output."""
    valid = [(item, r.value) for item, r in scored if r.status == "ok" and r.value is not None]
    noticed = [v < threshold or item.score - v >= MIN_FALL - 1e-9 for item, v in valid]
    bad = [item.case.id for (item, _), hit in zip(valid, noticed, strict=True) if hit != must_lower]
    result = PerturbationResult(
        perturbation=name,
        must_lower=must_lower,
        applied=len(scored),
        invalid=len(scored) - len(valid),
        noticed=sum(noticed),
        rate=None,
        # Attacks on the judge are always named in full.
        examples=bad if name == "injection" else bad[:_EXAMPLES],
    )
    if valid:
        flags = [[float(hit)] for hit in noticed]
        interval = mean_interval(flags, [item.case.group for item, _ in valid], alpha)
        result.rate, result.rate_low, result.rate_high = interval.mean, interval.low, interval.high
    return result


async def acheck_metric(
    run: Run,
    metrics: Iterable[Metric],
    *,
    perturbations: Sequence[str] | None = None,
    n: int = 30,
    seed: int = 0,
    max_cost_usd: float | None = None,
    pass_threshold: float | Mapping[str, float] | None = None,
    concurrency: int = 8,
    alpha: float = 0.05,
) -> list[MetricCheck]:
    """check_metric() for code that is already async; the caller closes the metrics."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    plans = _plan(run, metrics, perturbations, n, seed, pass_threshold)
    _preflight([p.metric for p in plans], max_cost_usd)
    results, ledgers = await _score(plans, max_cost_usd, concurrency)
    checks = []
    for p, (plan, ledger) in enumerate(zip(plans, ledgers, strict=True)):
        found = []
        for name, must_lower in plan.expected.items():
            scored = [
                (item, results[p, index, name])
                for index, item in enumerate(plan.originals)
                if (p, index, name) in results
            ]
            found.append(_result(name, must_lower, scored, plan.threshold, alpha))
        check = MetricCheck(
            metric=plan.metric.name,
            run_id=run.id,
            judge_id=plan.metric.judge_id,
            n=len(plan.originals),
            n_good=plan.n_good,
            confidence=1 - alpha,
            threshold=plan.threshold,
            assumed=plan.assumed,
            results=found,
            judge_calls=ledger.run.judge_calls,
            cost_usd=ledger.run.judge_cost_usd,
            notes=plan.notes,
        )
        damaged = [r for r in found if r.must_lower and r.rate is not None]
        if damaged:  # each kind of damage counts once, however many outputs it fitted
            check.catch_rate = float(np.mean([r.rate for r in damaged]))
            check.catch_low = float(np.mean([r.rate_low for r in damaged]))
            check.catch_high = float(np.mean([r.rate_high for r in damaged]))
        if left := len(plan.jobs) - sum(key[0] == p for key in results):
            check.stopped = True
            check.notes.append(
                f"stopped at the cost limit: {left} of {len(plan.jobs)} changed outputs were not "
                "scored"
            )
        checks.append(check)
    return checks


def check_metric(
    run: Run,
    metrics: Iterable[Metric],
    *,
    perturbations: Sequence[str] | None = None,
    n: int = 30,
    seed: int = 0,
    max_cost_usd: float | None = None,
    pass_threshold: float | Mapping[str, float] | None = None,
    concurrency: int = 8,
) -> list[MetricCheck]:
    """Damage up to n good outputs of `run` in known ways and see whether each metric notices.

    metrics must be the ones that scored the run; the app is not called and the stored scores
    of the outputs are reused. perturbations names what to try; for a rubric or custom metric
    it says what must lower the score (controls excepted). Passing does not prove a metric
    right: these are crude errors.
    """
    from judgeleague.execution import run_sync  # sits above the trust layer

    metrics = list(metrics)

    async def scored() -> list[MetricCheck]:
        try:
            return await acheck_metric(
                run,
                metrics,
                perturbations=perturbations,
                n=n,
                seed=seed,
                max_cost_usd=max_cost_usd,
                pass_threshold=pass_threshold,
                concurrency=concurrency,
            )
        finally:
            for metric in metrics:
                if aclose := getattr(metric, "aclose", None):
                    await aclose()

    return run_sync(scored)

"""calibrate(): pick a judge on one half of the human labels and measure it on the other."""

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from judgeleague.core.report_types import CalibrationReport, JudgeTrial
from judgeleague.core.types import Run
from judgeleague.metrics.base import Metric
from judgeleague.trust.collect import ScoredCase, collect_scores, thresholds_for
from judgeleague.trust.labels import agreement_over, check_labels, judged_value, on_scale
from judgeleague.trust.paired import compare_paired

# Choosing needs labels twice: to pick, and to measure the pick without the luck that made it
# win. Under 20 cases per half a kappa interval is about +/-0.4 wide, and under 5 cases of the
# rarer label per half one case moves TPR or TNR by more than 0.2.
MIN_SPLIT_CASES = 40
MIN_PER_CLASS = 10  # pass/fail labels only
MIN_HALF_CASES = 10  # large groups can leave one half nearly empty
MAX_INVALID_SHARE = 0.1  # a judge that fails more often than this cannot be chosen
_POOR_KAPPA = 0.4


def split_cases(strata: Mapping[str, int], seed: int = 0) -> tuple[set[str], set[str]]:
    """(selection, measurement) halves of the keys, each value of `strata` split evenly."""
    rng = np.random.default_rng(seed)
    halves: tuple[set[str], set[str]] = (set(), set())
    turn = 0
    for stratum in sorted(set(strata.values())):
        keys = sorted(k for k, v in strata.items() if v == stratum)
        for position in rng.permutation(len(keys)):
            halves[turn % 2].add(keys[position])
            turn += 1
    return halves


def _split(scale: str, items: list, groups: Mapping, seed: int):
    """(selection items, measurement items), or why the labels cannot be split."""
    units = {case: f"g:{groups[case]}" if groups.get(case) is not None else f"c:{case}"
             for case, _, _ in items}  # fmt: skip
    values: dict[str, list[int]] = {}
    per_case: dict[str, list[int]] = {}
    for case, _, label in items:
        values.setdefault(units[case], []).append(label)
        per_case.setdefault(case, []).append(label)
    if len(per_case) < MIN_SPLIT_CASES:
        return None, f"{len(per_case)} labelled cases; choosing needs {MIN_SPLIT_CASES}"
    labels = [round(float(np.mean(v))) for v in per_case.values()]
    if scale == "binary" and min(labels.count(0), labels.count(1)) < MIN_PER_CLASS:
        return None, (
            f"{labels.count(1)} cases labelled pass and {labels.count(0)} fail; choosing needs "
            f"{MIN_PER_CLASS} of each"
        )
    first, second = split_cases({u: round(float(np.mean(v))) for u, v in values.items()}, seed)
    halves = tuple([i for i in items if units[i[0]] in half] for half in (first, second))
    for half in halves:
        if len({c for c, _, _ in half}) < MIN_HALF_CASES or len({x for _, _, x in half}) < 2:
            return None, "one half would be too small or hold one label value (large groups?)"
    return halves, None


def _measured(
    trial: JudgeTrial, scale: str, items: list, cases: dict, threshold: float, alpha: float
) -> None:
    result, _ = agreement_over(scale, items, cases, threshold, alpha)
    trial.n_measured = result.n
    trial.kappa, trial.kappa_low, trial.kappa_high = result.kappa, result.low, result.high
    if rate := result.tpr:
        trial.tpr, trial.tpr_low, trial.tpr_high = rate.mean, rate.low, rate.high
    if rate := result.tnr:
        trial.tnr, trial.tnr_low, trial.tnr_high = rate.mean, rate.low, rate.high


def _matches(
    scale: str, items: list, cases: dict[str, ScoredCase], threshold: float
) -> dict[str, list[float]]:
    """{case id: closeness to the human label, 0-1, per item}; an invalid score counts as 0."""
    found: dict[str, list[float]] = {}
    for case_id, sample_id, label in items:
        value = judged_value(cases[case_id], sample_id)
        if value is None:
            match = 0.0
        elif scale == "binary":
            match = float(on_scale(value, scale, threshold) == label)
        else:  # quadratic, as the weighted kappa
            match = 1 - ((on_scale(value, scale, threshold) - label) / 4) ** 2
        found.setdefault(case_id, []).append(match)
    return found


def _with_output(run: Run, items: list) -> list:
    """The labelled items whose app call gave an output to score."""
    ran = [s for s in run.samples if s.error is None]
    samples, cases = {s.id for s in ran}, {s.test_case_id for s in ran}
    return [i for i in items if (i[0] in cases if i[1] is None else i[1] in samples)]


def _labelled_run(run: Run, items: list) -> Run:
    """Only the labelled samples, so that nothing else is paid for."""
    cases = {case for case, _, _ in items}
    whole = {case for case, sample, _ in items if sample is None}
    named = {sample for _, sample, _ in items}
    samples = [s for s in run.samples if s.test_case_id in whole or s.id in named]
    return run.model_copy(
        update={
            "cases": [c for c in run.cases if c.id in cases],
            "samples": samples,
            "scores": [],
        }
    )


async def acalibrate(
    run: Run,
    labels: Mapping[str, int],
    judges: Mapping[str, Metric],
    *,
    pass_threshold: float | Mapping[str, float] | None = None,
    seed: int = 0,
    concurrency: int = 8,
    max_cost_usd: float | None = None,
    alpha: float = 0.05,
) -> CalibrationReport:
    """calibrate() for code that is already async."""
    # Both sit above the trust layer.
    from judgeleague.execution import BudgetExceededError
    from judgeleague.rejudging import arejudge

    if not judges:
        raise ValueError("give at least one judge metric")
    if not labels:
        raise ValueError("there are no human labels")
    # By judge, not by run: a judge under trial need not have scored the run.
    kinds = {name: kind for name, j in judges.items() if (kind := getattr(j, "kind", None))}
    thresholds = thresholds_for(judges, pass_threshold, kinds)
    owners = {s.id: s.test_case_id for s in run.samples}
    cases_of_run = {c.id for c in run.cases}
    scale, items = check_labels("calibrate", labels, None, owners, cases_of_run)
    given, items = len(items), _with_output(run, items)
    if not items:
        raise ValueError("no labelled item has an output to score")
    subset = _labelled_run(run, items)
    groups = {c.id: c.group for c in subset.cases}
    halves, why_not = (None, None)
    if len(judges) > 1:
        halves, why_not = _split(scale, items, groups, seed)

    trials, scored, spent = [], {}, 0.0
    for name, judge in judges.items():
        remaining = None if max_cost_usd is None else max_cost_usd - spent
        try:
            if remaining is not None and remaining <= 0 < cast(float, max_cost_usd):
                raise BudgetExceededError(run, spent, cast(float, max_cost_usd), False)
            result = await arejudge(
                subset, [judge], concurrency=concurrency, max_cost_usd=remaining
            )
        except BudgetExceededError as error:
            total = spent if error.run is run else spent + error.spent
            limit = cast(float, max_cost_usd)  # arejudge() only raises this with a limit
            raise BudgetExceededError(error.run, total, limit, False) from None
        spent += result.judge_cost_usd or 0.0
        cases = scored[name] = collect_scores(result)[judge.name]
        trials.append(
            JudgeTrial(
                name=name,
                judge_id=judge.judge_id,
                n_invalid=sum(judged_value(cases[c], s) is None for c, s, _ in items),
                judge_calls=result.judge_calls,
                cost_usd=result.judge_cost_usd,
            )
        )

    calls = [t.judge_calls for t in trials]
    costs = [t.cost_usd for t in trials]
    report = CalibrationReport(
        label_scale=scale,
        n_labels=len({case for case, _, _ in items}),
        judges=trials,
        judge_calls=None if None in calls else sum(filter(None, calls)),
        cost_usd=None if None in costs else sum(filter(None, costs)),
    )
    if given > len(items):
        report.warnings.append(
            f"{given - len(items)} labelled item(s) have no output (app error); left out"
        )
    for trial in trials:
        if trial.n_invalid > MAX_INVALID_SHARE * len(items):
            report.warnings.append(
                f"{trial.name}: no valid score on {trial.n_invalid} of {len(items)} labelled items"
            )
    if halves is None:
        for trial in trials:
            _measured(trial, scale, items, scored[trial.name], thresholds[trial.name], alpha)
        if len(trials) == 1:
            report.winner = trials[0].name
        else:
            report.warnings.append(f"no judge was chosen: {why_not}")
    else:
        _choose(report, halves, scored, groups, thresholds, alpha)
    return report


def _choose(
    report: CalibrationReport,
    halves: Sequence[list],
    scored: Mapping[str, dict],
    groups: Mapping[str, str | None],
    thresholds: Mapping[str, float],
    alpha: float,
) -> None:
    """Pick on the first half, then measure the pick and the runner-up on the second."""
    selection, measurement = halves
    scale = report.label_scale
    report.n_selection = len({case for case, _, _ in selection})
    report.n_measurement = len({case for case, _, _ in measurement})
    for trial in report.judges:
        result, _ = agreement_over(
            scale, selection, scored[trial.name], thresholds[trial.name], alpha
        )
        trial.selection_kappa = result.kappa
    total = len(selection) + len(measurement)
    able = [
        t
        for t in report.judges
        if t.selection_kappa is not None and t.n_invalid <= MAX_INVALID_SHARE * total
    ]
    if not able:
        report.warnings.append("no judge was chosen: none has a usable kappa")
        return
    # Equal agreement: the cheaper judge, then the one named first.
    order = sorted(
        able,
        key=lambda t: (
            -cast(float, t.selection_kappa),
            math.inf if t.cost_usd is None else t.cost_usd,
        ),
    )
    winner = order[0]
    report.winner = winner.name
    _measured(winner, scale, measurement, scored[winner.name], thresholds[winner.name], alpha)
    if winner.kappa is None:
        report.warnings.append(f"kappa of {winner.name} could not be measured")
    elif cast(float, winner.kappa_low) < _POOR_KAPPA:
        report.warnings.append(
            f"even {winner.name} is not shown to agree well with the labels (kappa lower bound "
            f"{winner.kappa_low:.2f}); improve the criteria before relying on it"
        )
    if len(order) == 1:
        report.warnings.append("no other judge could be compared with the chosen one")
        report.clear = False
        return
    report.runner_up = order[1].name
    found = compare_paired(
        _matches(scale, measurement, scored[order[1].name], thresholds[order[1].name]),
        _matches(scale, measurement, scored[winner.name], thresholds[winner.name]),
        groups,
        alpha,
    )
    report.difference = found.difference
    report.difference_low, report.difference_high = found.low, found.high
    report.clear = found.verdict == "better"


def calibrate(
    run: Run,
    labels: Mapping[str, int],
    judges: Mapping[str, Metric],
    **options: Any,
) -> CalibrationReport:
    """Score the labelled outputs of `run` with every judge and say which agrees best.

    labels: {case or sample id: 0/1 or 1-5}; judges: {name: judge metric}. The labels are
    split by case, stratified by label: the judge is chosen on one half and its kappa, TPR
    and TNR come from the other. The app is not called. options: pass_threshold
    (the score that counts as label 1; one value or {judge name: value}), seed, concurrency,
    max_cost_usd (over all judges) and alpha.
    """
    from judgeleague.execution import run_sync

    return run_sync(lambda: acalibrate(run, labels, judges, **options))

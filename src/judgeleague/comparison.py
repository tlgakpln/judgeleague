"""Compare two runs case by case: did it get worse, or is it chance?"""

import re
from collections.abc import Iterable, Mapping
from typing import Any, Literal, cast

import numpy as np

from judgeleague.baseline import _HASHED, comparable, files_of
from judgeleague.core.lockfile import diff_locks
from judgeleague.core.report_types import (
    CaseChange,
    MetricComparison,
    RunComparison,
    UsageComparison,
)
from judgeleague.core.types import Run, TestCase
from judgeleague.metrics.requirements import exam
from judgeleague.trust.collect import (
    ScoredCase,
    check_names,
    collect_scores,
    kinds_of,
    thresholds_for,
)
from judgeleague.trust.dist import t_quantile
from judgeleague.trust.paired import Comparison, compare_paired, holm, sign_flip_pvalue
from judgeleague.trust.power import required_n
from judgeleague.trust.stats import cluster_codes, cluster_deviations, critical_bound

USEFUL_DIFFERENCE = 0.1
_Cases = Mapping[str, ScoredCase]


def input_start(case: TestCase | None, limit: int) -> str:
    """The beginning of the input on one line (a chat: the last user message); "" if unknown."""
    if case is None or _HASHED in case.metadata:
        return ""
    text = case.input
    if not isinstance(text, str):
        users = [m for m in text if m.role == "user"] or text
        content = users[-1].content
        if not isinstance(content, str):
            content = " ".join(getattr(p, "text", f"[{p.type}]") for p in content)
        text = content
    text = " ".join(text[: 4 * limit].split())
    return text if len(text) <= limit else text[:limit] + "\u2026"


def _name_cases(metrics: list[MetricComparison], runs: tuple[Run, Run]) -> None:
    """Put the start of the input beside ids that say nothing (made from the content)."""
    texts: dict[str, str] = {}
    for case in (c for run in runs for c in run.cases if _CONTENT_ID.fullmatch(c.id)):
        texts[case.id] = input_start(case, _ID_HINT) or texts.get(case.id, "")
    for item in metrics:
        for change in [*item.regressed, *item.improved]:
            change.input_start = texts.get(change.case_id, "")


def _case_ids(run: Run) -> set[str]:
    return {c.id for c in run.cases} | {s.test_case_id for s in run.samples}


def _paired(before: _Cases, after: _Cases, ids: list[str], groups, alpha: float) -> Comparison:
    both = [i for i in ids if before[i].values and after[i].values]
    return compare_paired(
        {i: before[i].values for i in both}, {i: after[i].values for i in both}, groups, alpha
    )


def _extreme(before: _Cases, after: _Cases, ids: list[str], groups, alpha: float) -> Comparison:
    """The comparison least kind to the candidate: its invalid scores 0, the baseline's 1."""
    ids = [i for i in ids if before[i].slots and after[i].slots]
    ids = [i for i in ids if before[i].values or after[i].values]
    old = {i: before[i].filled(1.0) for i in ids}
    return compare_paired(old, {i: after[i].filled(0.0) for i in ids}, groups, alpha)


_CONTENT_ID = re.compile(r"tc-[0-9a-f]{16}")  # the id of a case that was given none
_ID_HINT = 40  # characters of the input shown beside such an id

# A graded score may move without crossing the pass threshold; smaller moves are "unchanged".
_MIN_SHIFT = 0.1


def _change(before: ScoredCase, after: ScoredCase, threshold: float) -> tuple[float, CaseChange]:
    """(change of the pass rate or else of the mean, pass counts of one case)."""
    counts: dict[str, Any] = {}
    for side, case in (("before", before), ("after", after)):
        counts[f"passed_{side}"] = sum(v >= threshold for v in case.values)
        counts[f"runs_{side}"] = len(case.samples)
        counts[f"invalid_{side}"] = len(case.samples) - len(case.values)
        counts[f"mean_{side}"] = float(np.mean(case.values)) if case.values else None
    old, new = (
        counts[f"passed_{side}"] / max(counts[f"runs_{side}"], 1) for side in ("before", "after")
    )
    delta = new - old
    if not delta and before.values and after.values:
        shift = counts["mean_after"] - counts["mean_before"]
        delta = shift if abs(shift) >= _MIN_SHIFT - 1e-9 else 0.0
    return delta, CaseChange(case_id=before.id, **counts)


def _metric(
    name: str,
    result: Comparison,
    before: _Cases,
    after: _Cases,
    ids: list[str],
    groups,
    threshold: float,
    critical: bool,
    useful: float,
    alpha: float,
    alpha_bound: float,
) -> MetricComparison:
    measured = result.n > 0
    interval = result.method != "range"
    item = MetricComparison(
        metric=name,
        verdict=result.verdict,
        threshold=threshold,
        n=result.n,
        method=result.method,
        useful_difference=useful,
        mean_baseline=result.mean_baseline if measured else None,
        mean_candidate=result.mean_candidate if measured else None,
        difference=result.difference if measured else None,
        low=result.low if interval else None,
        high=result.high if interval else None,
        confidence=result.confidence if interval else None,
        p_value=result.p_value if interval else None,
        p_adjusted=result.p_adjusted,
        invalid_baseline=sum(v is None for i in ids for v in before[i].slots),
        invalid_candidate=sum(v is None for i in ids for v in after[i].slots),
        unscored_baseline=[i for i in ids if not before[i].values],
        unscored_candidate=[i for i in ids if not after[i].values],
    )
    changes = [_change(before[i], after[i], threshold) for i in ids]
    for delta, change in sorted(changes, key=lambda c: -abs(c[0])):  # largest change first
        bucket = item.regressed if delta < 0 else item.improved if delta > 0 else item.unchanged
        bucket.append(change)
    if item.invalid_baseline or item.invalid_candidate:
        level = 1 - result.confidence
        worst = _extreme(before, after, ids, groups, level).verdict
        # An improvement that only exists because failed scores were dropped is not claimed.
        if item.verdict == "better" and worst != "better":
            item.verdict = "inconclusive"
        item.worse_if_invalid_failed = item.verdict != "worse" and worst == "worse"
    if item.verdict == "inconclusive" and interval:
        try:
            item.required_n = required_n(result, useful, alpha=alpha)
        except ValueError:  # beyond any realistic number of cases
            pass
    if critical:

        def violating(cases: _Cases, among: Iterable[str]) -> list[str]:
            return [
                i for i in among if any(v is not None and v < threshold for v in cases[i].slots)
            ]

        item.critical_violations = violating(after, sorted(after))
        old = set(violating(before, before))
        item.new_violations = [i for i in item.critical_violations if i not in old]
        checked = [i for i in sorted(after) if after[i].values]
        item.critical_checked = len(checked)
        if checked:
            flags = [[v < threshold for v in after[i].slots if v is not None] for i in checked]
            bound = critical_bound(flags, [groups.get(i) for i in checked], 1 - alpha_bound)
            item.violation_rate_upper = bound.rate_upper
    return item


def _usage(
    name: Literal["latency_ms", "cost_usd"],
    baseline: Run,
    candidate: Run,
    groups: Mapping[str, str | None],
    limit: float | None,
    alpha: float,
) -> UsageComparison:
    """Per-case mean difference: t interval, called a change only if a sign-flip test agrees."""

    def per_case(run: Run) -> dict[str, float]:
        found: dict[str, list[float]] = {}
        for sample in run.samples:  # a failed call says nothing about speed or price
            if (value := getattr(sample, name)) is not None and sample.error is None:
                found.setdefault(sample.test_case_id, []).append(value)
        return {key: float(np.mean(values)) for key, values in found.items()}

    before, after = per_case(baseline), per_case(candidate)
    ids = sorted(before.keys() & after.keys())
    result = UsageComparison(name=name, n=len(ids), limit=limit)
    if limit is not None:
        values = [v for s in candidate.samples if (v := getattr(s, name)) is not None]
        if values:
            result.max_observed = max(values)
            result.over_limit = sum(v > limit for v in values)
            result.exceeded = result.over_limit > 0
    if not ids:
        return result
    old, new = (np.array([side[i] for i in ids]) for side in (before, after))
    diffs = new - old
    result.mean_baseline, result.mean_candidate = float(old.mean()), float(new.mean())
    result.difference = float(diffs.mean())
    result.verdict = "inconclusive"
    codes = cluster_codes([groups.get(i) for i in ids], len(ids))
    units = int(codes.max()) + 1
    if units < 2:
        return result
    deviations = cluster_deviations(diffs, codes)
    se = float(np.sqrt((deviations**2).sum() / (units * (units - 1))))
    if se > 1e-12 * max(abs(result.difference), 1e-12):  # a zero-width interval is not shown
        half = t_quantile(alpha, units - 1) * se
        result.low, result.high = result.difference - half, result.difference + half
    scale = float(np.max(np.abs(diffs))) or 1.0
    result.p_value = sign_flip_pvalue(np.bincount(codes, weights=diffs / scale))
    clear = result.low is None or result.low > 0 or cast(float, result.high) < 0
    if result.p_value < alpha and clear and result.difference != 0:
        result.verdict = "higher" if result.difference > 0 else "lower"
    return result


def _warnings(baseline: Run, candidate: Run, common: list[str]) -> list[str]:
    warnings = []
    if not common:
        warnings.append("no case id is present in both runs: nothing could be compared")
    old, new = ({c.id: c for c in run.cases} for run in (baseline, candidate))
    if not old or not new:
        warnings.append("a run has no stored cases: inputs could not be checked for equality")
    changed = [
        i
        for i in common
        if i in old
        and i in new
        and (old[i].input, old[i].expected) != (new[i].input, new[i].expected)
    ]
    if common and any(
        run.lock.get("import", {}).get("ids") == "row" for run in (baseline, candidate)
    ):
        warnings.append(
            "cases were paired by row position, because a run was imported without an id or "
            "input column: the same results in another row order give wrong changes; add an id "
            'column, or name one with columns={"your_column": "id"} (--column your_column=id)'
        )
    if changed:
        warnings.append(f"same case id but different input or expected: {', '.join(changed)}")
    swapped = []
    for i in common:
        held = {files_of(cases[i]) for cases in (old, new) if i in cases}
        if len(held) == 2 and None not in held:  # None: not known
            swapped.append(i)
    if swapped:
        warnings.append(f"same case id but different attachments: {', '.join(swapped)}")
    if all("requirements" in kinds_of(run).values() for run in (baseline, candidate)):
        asked = [i for i in common if i in old and i in new and exam(old[i]) != exam(new[i])]
        if asked:
            warnings.append(
                f"same case id but different questions, so their scores are not comparable: "
                f"{', '.join(asked)}"
            )
    judges = [
        {(s.metric, s.judge_id) for s in run.scores if s.judge_id} for run in (baseline, candidate)
    ]
    shared = {m for m, _ in judges[0]} & {m for m, _ in judges[1]}
    for metric in sorted({m for m, _ in judges[0] ^ judges[1]} & shared):
        warnings.append(f"{metric}: the judge differs between the runs")
    if all("judges" in run.lock for run in (baseline, candidate)):
        # A changed judge can look like a changed app.
        warnings += [f"judge drift: {c}" for c in diff_locks(baseline.lock, candidate.lock)[0]]
    for run in (baseline, candidate):
        if not run.complete:
            warnings.append(f"run {run.id} is unfinished: its missing samples count as invalid")
    return warnings


def compare(
    baseline: Run,
    candidate: Run,
    *,
    critical: Iterable[str] = (),
    pass_threshold: float | Mapping[str, float] | None = None,
    useful_difference: float = USEFUL_DIFFERENCE,
    max_latency_ms: float | None = None,
    max_cost_usd: float | None = None,
    alpha: float = 0.05,
) -> RunComparison:
    """Paired comparison of every shared metric by case id, Holm-corrected across metrics."""
    given = (baseline, candidate)  # a baseline file makes comparable() hash every input
    baseline, candidate = comparable(baseline, candidate)
    before, after = collect_scores(baseline), collect_scores(candidate)
    critical = {critical} if isinstance(critical, str) else set(critical)
    check_names(critical, before.keys() | after.keys(), "critical")
    thresholds = thresholds_for(
        before.keys() | after.keys(), pass_threshold, kinds_of(candidate, baseline)
    )
    common = sorted(_case_ids(baseline) & _case_ids(candidate))
    groups = {c.id: c.group for c in [*baseline.cases, *candidate.cases]}
    shared = sorted(before.keys() & after.keys())
    raw = {m: _paired(before[m], after[m], common, groups, alpha) for m in shared}
    family = {m: r for m, r in raw.items() if r.method != "range"}
    results = raw | holm(family, alpha)
    # A case whose traces the metric never scored on one side is left out, not counted invalid.
    scored = {m: [i for i in common if before[m][i].slots and after[m][i].slots] for m in shared}
    metrics = [
        _metric(
            m,
            results[m],
            before[m],
            after[m],
            scored[m],
            groups,
            thresholds[m],
            m in critical,
            useful_difference,
            alpha / max(len(family), 1),
            alpha,
        )
        for m in shared
    ]
    _name_cases(metrics, given)
    warnings = _warnings(baseline, candidate, common)
    for m in shared:
        for side, cases in (("baseline", before[m]), ("candidate", after[m])):
            if missed := sum(len(c.unscored) for c in cases.values()):
                found = sum(len(c.samples) for c in cases.values())
                warnings.append(
                    f"{m}: scored on {found} of {found + missed} traces in the {side}; the "
                    "difference speaks only for cases scored in both"
                )
    for m in sorted(critical - set(shared)):
        warnings.append(f"critical metric {m} is not in both runs and was not compared")
    for item in metrics:
        if item.worse_if_invalid_failed:
            warnings.append(f"{item.metric}: worse if the invalid scores are counted as failures")
    return RunComparison(
        baseline_id=baseline.id,
        candidate_id=candidate.id,
        metrics=metrics,
        latency=_usage("latency_ms", baseline, candidate, groups, max_latency_ms, alpha),
        cost=_usage("cost_usd", baseline, candidate, groups, max_cost_usd, alpha),
        only_baseline=sorted(_case_ids(baseline) - _case_ids(candidate)),
        only_candidate=sorted(_case_ids(candidate) - _case_ids(baseline)),
        metrics_only_baseline=sorted(before.keys() - after.keys()),
        metrics_only_candidate=sorted(after.keys() - before.keys()),
        n_errors_baseline=sum(s.error is not None for s in baseline.samples),
        n_errors_candidate=sum(s.error is not None for s in candidate.samples),
        warnings=warnings,
    )

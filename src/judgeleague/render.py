"""Plain-text and JSON output of trust reports, calibrations and run comparisons."""

import json
from collections.abc import Sequence
from typing import cast

from judgeleague.core.report_types import (
    CalibrationReport,
    CaseChange,
    MetricCheck,
    MetricComparison,
    PassRate,
    RunComparison,
    TrustReport,
    UsageComparison,
)
from judgeleague.render_base import MISSING, SHOWN, WIDTH, listed, row, safe, span, wrap
from judgeleague.render_trust import calibration_lines, check_lines, trust_lines
from judgeleague.trust.collect import PASS_THRESHOLD

__all__ = ["WIDTH", "pass_rates_text", "safe", "to_json", "to_text"]


def _headline(result: RunComparison) -> list[str]:
    worse = [m for m in result.metrics if m.verdict == "worse"]
    new = [m for m in result.metrics if m.new_violations]
    possible = [m for m in result.metrics if m.worse_if_invalid_failed]
    regressed = sorted({c.case_id for m in result.metrics for c in m.regressed})
    lower = [m.metric for m in result.metrics if m.difference is not None and m.difference < 0]
    lines = []
    for m in new:
        broken = listed(cast(list[str], m.new_violations))
        lines += wrap(f"BROKE: new violation of critical metric {m.metric}: {broken}")
    for m in worse:
        fall = -cast(float, m.difference)  # a "worse" verdict has a difference
        lines += wrap(f"BROKE: {m.metric} got worse by {fall:.2f}; chance does not explain it.")
    for m in result.metrics:
        if m.critical_violations and not m.new_violations:
            lines += wrap(
                f"CRITICAL: {m.metric} is still violated in: {listed(m.critical_violations)}"
            )
    if not (worse or new):
        if not any(m.n for m in result.metrics):
            lines += wrap(f"UNKNOWN: no score could be compared; {MISSING}.")
        elif possible:
            names = ", ".join(m.metric for m in possible)
            lines += wrap(f"POSSIBLY BROKE: {names} is worse if invalid scores count as failures.")
        elif regressed and all(m.verdict == "better" for m in result.metrics):
            lines += wrap(
                f"IMPROVED: better than chance explains, but {len(regressed)} case(s) got worse."
            )
        elif regressed or lower:
            what = f"{len(regressed)} case(s) got worse"
            if not regressed:
                what = f"the mean of {', '.join(lower)} is lower"
            lines += wrap(f"NOT PROVEN: {what}, but this could be chance.")
        elif all(m.verdict == "better" for m in result.metrics):
            lines += wrap("IMPROVED: better than chance explains, and no case got worse.")
        else:
            lines += wrap("NO REGRESSION SEEN: no case passes less often than before.")
    if any(m.verdict == "inconclusive" for m in result.metrics):
        lines += wrap("'No difference found' does not mean the runs are the same.")
    if result.n_errors_candidate > result.n_errors_baseline:
        lines += wrap(
            f"APP ERRORS rose from {result.n_errors_baseline} to {result.n_errors_candidate} "
            "sample(s)."
        )
    for usage in (result.latency, result.cost):
        if usage.exceeded:
            lines += wrap(
                f"LIMIT EXCEEDED: {usage.name} above {usage.limit:g} in {usage.over_limit} "
                f"sample(s), worst {usage.max_observed:g}."
            )
    return lines


def _cases(label: str, changes: Sequence[CaseChange]) -> list[str]:
    if not changes:
        return []

    def counts(c: CaseChange) -> str:
        before, after = (c.passed_before, c.runs_before), (c.passed_after, c.runs_after)
        if before == after and None not in (c.mean_before, c.mean_after):
            return f"{c.mean_before:.2f} -> {c.mean_after:.2f}"  # a graded score, same verdict
        return "{}/{} -> {}/{}".format(*before, *after)

    def one(c: CaseChange) -> str:
        hint = f' "{c.input_start}"' if c.input_start else ""
        invalid = f", {c.invalid_after} invalid" if c.invalid_after else ""
        return f"{c.case_id}{hint} ({counts(c)}{invalid})"

    if not any(c.input_start for c in changes[:SHOWN]):
        return wrap(f"{label}: {listed([one(c) for c in changes])}", "  ")
    lines = wrap(f"{label}:", "  ")  # with inputs, one case per line stays readable
    for c in changes[:SHOWN]:
        lines += wrap(one(c), "    ")
    if len(changes) > SHOWN:
        lines += wrap(f"and {len(changes) - SHOWN} more", "    ")
    return lines


def _metric_details(m: MetricComparison) -> list[str]:
    lines = wrap(
        f"{m.metric}: {len(m.regressed)} case(s) worse, {len(m.improved)} better, "
        f"{len(m.unchanged)} unchanged"
    )
    lines += _cases("worse", m.regressed) + _cases("better", m.improved)
    if m.verdict == "inconclusive":
        needed = MISSING if m.required_n is None else f"about {m.required_n}"
        lines += wrap(
            f"no difference found; cases needed to detect {m.useful_difference:.2f}: {needed} "
            f"(have {m.n})",
            "  ",
        )
    if m.invalid_baseline or m.invalid_candidate:
        lines += wrap(
            f"invalid or missing scores: {m.invalid_baseline} before, {m.invalid_candidate} after; "
            f"cases left out of the difference: "
            f"{len({*m.unscored_baseline, *m.unscored_candidate})}",
            "  ",
        )
    if m.critical_checked == 0:
        lines += wrap("critical: no case could be checked; violation rate not measured", "  ")
    elif m.critical_checked is not None:
        ids = f": {listed(m.critical_violations)}" if m.critical_violations else ""
        found = len(cast(list, m.critical_violations))
        upper = 100 * cast(float, m.violation_rate_upper)  # measured when cases were checked
        lines += wrap(
            f"critical: {found} violations in {m.critical_checked} cases; the "
            f"true rate may still be up to {upper:.1f}%{ids}",
            "  ",
        )
    return lines


def _usage_line(usage: UsageComparison) -> list[str]:
    label = "latency (ms)" if usage.name == "latency_ms" else "cost (USD)"
    spec = ".0f" if usage.name == "latency_ms" else ".4g"
    if usage.difference is None:
        text = f"{label}: {MISSING}"
    else:
        outcome = "no clear change" if usage.verdict == "inconclusive" else usage.verdict
        text = (
            f"{label}: {usage.mean_baseline:{spec}} -> {usage.mean_candidate:{spec}}, "
            f"difference {usage.difference:+z{spec}} "
            f"[interval {span(usage.low, usage.high, spec)}] "
            f"on {usage.n} cases: {outcome}"
        )
    if usage.limit is not None:
        state = {None: MISSING, True: "EXCEEDED", False: "not exceeded"}[usage.exceeded]
        text += f"; limit {usage.limit:g}: {state}"
    return wrap(text)


def _comparison_text(result: RunComparison) -> list[str]:
    lines = _headline(result)
    widths = (22, 6, 6, 7, 16, 5, 12)
    head = ("metric", "before", "after", "change", "interval", "n", "verdict")
    lines += ["", row(list(zip(head, widths, strict=True)))]
    for m in result.metrics:
        cells = (
            m.metric,
            "-" if m.mean_baseline is None else f"{m.mean_baseline:.2f}",
            "-" if m.mean_candidate is None else f"{m.mean_candidate:.2f}",
            "-" if m.difference is None else f"{m.difference:+.2f}",
            span(m.low, m.high, "+.2f"),
            str(m.n),
            "inconclusive" if m.verdict == "inconclusive" else m.verdict.upper(),
        )
        lines.append(row(list(zip(cells, widths, strict=True))))
    if levels := sorted({m.confidence for m in result.metrics if m.confidence is not None}):
        shown = " / ".join(f"{100 * level:g}%" for level in levels)
        lines += wrap(f"Interval confidence {shown} (Holm correction over the metrics).")
    for m in result.metrics:
        lines += ["", *_metric_details(m)]
    lines += ["", *_usage_line(result.latency), *_usage_line(result.cost)]
    notes = list(result.warnings)
    for label, items in (
        ("cases only in the baseline", result.only_baseline),
        ("cases only in the candidate", result.only_candidate),
        ("metrics only in the baseline", result.metrics_only_baseline),
        ("metrics only in the candidate", result.metrics_only_candidate),
    ):
        if items:
            notes.append(f"{label} ({len(items)}): {listed(items)}")
    if result.n_errors_baseline or result.n_errors_candidate:
        notes.append(
            f"samples with app errors: {result.n_errors_baseline} before, "
            f"{result.n_errors_candidate} after"
        )
    if notes:
        lines += ["", "Warnings:"]
        for note in notes:
            lines += wrap(f"- {note}", "  ")
    return lines


def pass_rates_text(rates: Sequence[PassRate]) -> str:
    """The cases below their minimum pass rate, one line per metric; empty if there are none."""
    failed: dict[tuple[str, float, float | None], list[str]] = {}
    for r in rates:
        if not r.ok:
            invalid = f", {r.invalid} invalid" if r.invalid else ""
            item = f"{r.case_id} ({r.passed}/{r.runs}{invalid})"
            failed.setdefault((r.metric, r.required, r.threshold), []).append(item)
    lines = []
    for (metric, required, threshold), cases in failed.items():
        usual = threshold in (None, PASS_THRESHOLD)
        mark = "" if usual else f" (a score passes at {threshold:g})"
        lines += wrap(
            f"BELOW MINIMUM PASS RATE: {metric} needs {required:g} per case{mark}; "
            f"{len(cases)} case(s) miss it: {listed(cases)}"
        )
    return "".join(f"{line}\n" for line in lines)


_Result = (
    RunComparison | CalibrationReport | MetricCheck | Sequence[TrustReport] | Sequence[MetricCheck]
)


def _checks(result: object) -> list[MetricCheck] | None:
    """The metric tests if that is what was given."""
    if isinstance(result, MetricCheck):
        return [result]
    if isinstance(result, Sequence) and result and isinstance(result[0], MetricCheck):
        return list(result)
    return None


def to_text(result: _Result, *, compared: bool = False) -> str:
    """Readable terminal output, at most WIDTH columns, printable on a cp1254 console.

    compared=True says that a comparison is printed too, so trust reports do not ask for one.
    """
    if isinstance(result, RunComparison):
        lines = _comparison_text(result)
    elif isinstance(result, CalibrationReport):
        lines = calibration_lines(result)
    elif checks := _checks(result):
        lines = check_lines(checks)
    else:
        lines = trust_lines(cast(Sequence[TrustReport], result), compared=compared)
    return "\n".join(lines) + "\n"


def to_json(result: _Result) -> str:
    """Stable machine-readable output; never contains NaN."""
    if isinstance(result, RunComparison):
        payload = {"kind": "run_comparison", "version": 1, **result.model_dump(mode="json")}
    elif isinstance(result, CalibrationReport):
        payload = {"kind": "calibration", "version": 1, **result.model_dump(mode="json")}
    elif checks := _checks(result):
        dumped = [c.model_dump(mode="json") for c in checks]
        payload = {"kind": "metric_check", "version": 1, "checks": dumped}
    else:
        reports = [r.model_dump(mode="json") for r in cast(Sequence[TrustReport], result)]
        payload = {"kind": "trust_reports", "version": 1, "reports": reports}
    return json.dumps(payload, indent=2, allow_nan=False)

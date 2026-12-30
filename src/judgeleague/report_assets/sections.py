"""HTML of the parts that stay readable without JavaScript."""

from collections.abc import Sequence
from statistics import median
from typing import cast

from judgeleague.core.report_types import CaseChange, MetricComparison, RunComparison, TrustReport
from judgeleague.core.types import Run
from judgeleague.render import _comparison_text, _headline, _usage_line
from judgeleague.render_base import MISSING, number, span
from judgeleague.render_trust import _bias, _corrected, pass_mark, trust_lines
from judgeleague.report_assets.text import esc

_SIGNS = {
    "reliable": "✓",
    "suspect": "!",
    "unreliable": "✕",
    "unverified": "?",
    "better": "▲",
    "worse": "▼",
    "inconclusive": "?",
}
_LISTED = 20  # cases of a worse or better list; the case list has all of them


def _joined(lines: Sequence[str]) -> list[str]:
    """Undo the terminal wrapping: an indented line continues the one before it."""
    result: list[str] = []
    for line in lines:
        if line.startswith("  ") and result:
            result[-1] += " " + line.strip()
        elif line:
            result.append(line)
    return result


def _items(texts: Sequence[str], css: str = "") -> str:
    if not texts:
        return ""
    return f'<ul class="{css}">' + "".join(f"<li>{esc(t)}</li>" for t in texts) + "</ul>"


def headline(reports: Sequence[TrustReport], comparison: RunComparison | None) -> str:
    """The first lines of the terminal output, word for word."""
    if comparison:
        lines = _headline(comparison)
    else:
        lines = trust_lines(reports)
        lines = lines[: lines.index("")] if "" in lines else lines
    paragraphs = "".join(f"<p>{esc(line)}</p>" for line in _joined(lines))
    return f'<div class="headline">{paragraphs}</div>'


def _verdict(word: str | None) -> str:
    if word is None:
        return MISSING
    return f'<span class="verdict {word}"><b>{_SIGNS[word]}</b> {word}</span>'


def _bar(low: float | None, mid: float | None, high: float | None, bounds, zero=False) -> str:
    """An interval as a line with end marks and the value as a block."""
    if mid is None or low is None or high is None:
        return ""
    start, end = bounds

    def x(value: float) -> str:
        return f"{2 + 196 * (min(max(value, start), end) - start) / (end - start):.1f}"

    axis = f'<line class="zero" x1="{x(0)}" x2="{x(0)}" y1="0" y2="16"/>' if zero else ""
    return (
        '<svg class="bar" viewBox="0 0 200 16" aria-hidden="true" focusable="false">'
        f'<line class="axis" x1="2" x2="198" y1="8" y2="8"/>{axis}'
        f'<path class="whisker" d="M{x(low)} 3V13M{x(low)} 8H{x(high)}M{x(high)} 3V13"/>'
        f'<circle cx="{x(mid)}" cy="8" r="4"/></svg>'
    )


def _cell(label: str, body: str) -> str:
    return f'<td data-label="{label}">{body}</td>'


def _table(head: Sequence[str], rows: str, caption: str) -> str:
    cells = "".join(f'<th scope="col">{h}</th>' for h in head)
    return (
        f'<table class="metrics"><caption class="hidden">{caption}</caption>'
        f"<thead><tr>{cells}</tr></thead>{rows}</table>"
    )


def _reasons(r: TrustReport) -> list[str]:
    texts = list(r.reasons)
    if mark := pass_mark(r):
        texts.append(mark)
    if r.worst_low is not None:
        texts.append(
            f"if invalid scores were all 0 or all 1: mean {r.worst_mean_low:.2f} .. "
            f"{r.worst_mean_high:.2f}, interval {r.worst_low:.2f} .. {r.worst_high:.2f}"
        )
    if r.has_judge and r.judge_agreement is None and r.tpr is None and r.tnr is None:
        texts.append(f"agreement with human labels: {MISSING}")
    elif r.has_judge:
        texts.append(
            f"judge catches passes (TPR) {number(r.tpr)} [{span(r.tpr_low, r.tpr_high)}], "
            f"fails (TNR) {number(r.tnr)} [{span(r.tnr_low, r.tnr_high)}]"
        )
    if r.has_judge:
        for lines in (_corrected(r), _bias(r)):
            found = _joined([line[2:] for line in lines])
            texts += [line.removeprefix("- ") for line in found]
    if r.critical and r.violations is not None:
        texts.append(
            f"critical: {r.violations} violations in {r.n} cases; the true rate may still be "
            f"up to {100 * cast(float, r.violation_rate_upper):.1f}%"
        )
    if r.catch_rate is not None:
        texts.append(
            f"perturbation catch rate {r.catch_rate:.2f} ({span(r.catch_low, r.catch_high)})"
        )
    return texts


def metrics(reports: Sequence[TrustReport]) -> str:
    """The trust table: mean with interval, verdict with reasons, invalid, kappa, correction."""
    level = next((r.confidence for r in reports if r.confidence is not None), 0.95)
    rows = ""
    for r in reports:
        name = f"{r.metric} [{r.segment}]" if r.segment else r.metric
        kappa = MISSING if r.has_judge else "no judge"
        if r.judge_agreement is not None:
            kappa = f"{r.judge_agreement:.2f} (low {r.judge_agreement_low:.2f})"
        mean = (
            f"<strong>{number(r.mean)}</strong> <span class=muted>"
            f"{span(r.ci_low, r.ci_high)}</span>"
            f"{_bar(r.ci_low, r.mean, r.ci_high, (0, 1))}"
        )
        corrected = MISSING
        if r.corrected_mean is not None:
            corrected = f"{r.corrected_mean:.2f} ({span(r.corrected_low, r.corrected_high)})"
        critical = " <span class=tag>critical</span>" if r.critical else ""
        rows += (
            f'<tbody><tr><th scope="row">{esc(name)}{critical}</th>'
            + _cell(f"Mean, {100 * level:g}% interval", mean)
            + _cell("Verdict", _verdict(r.verdict))
            + _cell("Cases", str(r.n))
            + _cell("Invalid scores", str(r.n_invalid))
            + _cell("Kappa", kappa)
            + _cell("Corrected mean", corrected)
            + f'</tr><tr class="why"><td colspan="7">{_items(_reasons(r), "reasons")}</td></tr>'
            "</tbody>"
        )
    head = ("Metric", f"Mean, {100 * level:g}% interval", "Verdict", "Cases", "Invalid scores")
    return _table((*head, "Kappa", "Corrected mean"), rows, "Trust in the metrics")


def _case_list(
    title: str, changes: Sequence[CaseChange], where: dict[str, tuple[int, str]], word: str
) -> str:
    if not changes:
        return ""
    items = ""
    for c in changes[:_LISTED]:
        index, start = where.get(c.case_id, (None, ""))
        link = "" if index is None else f' data-case="{index}"'
        counts = f"passed {c.passed_before}/{c.runs_before} → {c.passed_after}/{c.runs_after}"
        if c.mean_before is not None and c.mean_after is not None:
            counts += f", mean {c.mean_before:.2f} → {c.mean_after:.2f}"
        items += (
            f"<li><span class=open{link}>{esc(start or c.case_id)}</span>"
            f" <span class=muted>{esc(c.case_id) + ' · ' if start else ''}{counts}</span></li>"
        )
    more = len(changes) - _LISTED
    if more > 0:
        items += f"<li class=muted>{more} more: use the “{word}” filter in the case list.</li>"
    return f"<h4>{esc(title)} ({len(changes)})</h4><ul>{items}</ul>"


def _verdict_details(m: MetricComparison) -> str:
    if m.verdict != "inconclusive":
        return ""
    needed = MISSING if m.required_n is None else f"about {m.required_n}"
    text = f"no difference found; cases needed to detect {m.useful_difference:.2f}: {needed}"
    return f"<p>{esc(m.metric)}: {text} (have {m.n}).</p>"


def comparison_section(result: RunComparison, where: dict[str, tuple[int, str]]) -> str:
    """Before and after, the difference with a zero line, and the cases that changed."""
    ends = [abs(v) for m in result.metrics for v in (m.low, m.high) if v is not None]
    limit = max([0.1, *ends])
    level = next((m.confidence for m in result.metrics if m.confidence is not None), 0.95)
    rows = ""
    for m in result.metrics:
        change = "-" if m.difference is None else f"{m.difference:+.2f}"
        interval = (
            f"<span class=muted>{span(m.low, m.high, '+.2f')}</span>"
            f"{_bar(m.low, m.difference, m.high, (-limit, limit), zero=True)}"
        )
        rows += (
            f'<tbody><tr><th scope="row">{esc(m.metric)}</th>'
            + _cell("Before", number(m.mean_baseline))
            + _cell("After", number(m.mean_candidate))
            + _cell("Change", change)
            + _cell(f"Difference, {100 * level:g}% interval", interval)
            + _cell("Cases", str(m.n))
            + _cell("Verdict", _verdict(m.verdict))
            + "</tr></tbody>"
        )
    head = ("Metric", "Before", "After", "Change", f"Difference, {100 * level:g}% interval")
    out = _table((*head, "Cases", "Verdict"), rows, "Comparison with the baseline")
    for m in result.metrics:
        out += _verdict_details(m)
        out += _case_list(f"{m.metric}: worse", m.regressed, where, "worse")
        out += _case_list(f"{m.metric}: better", m.improved, where, "better")
    lines = _comparison_text(result)
    tail = lines[lines.index("Warnings:") + 1 :] if "Warnings:" in lines else []
    notes = _joined([line[2:] for line in tail])
    usage = _joined(_usage_line(result.latency) + _usage_line(result.cost))
    out += _items(usage)
    if notes:
        out += "<h3>Warnings</h3>" + _items([n.removeprefix("- ") for n in notes])
    return out


def _known(values: list, total: int, text) -> str:
    if not values:
        return MISSING
    part = f" (known for {len(values)} of {total} samples)" if len(values) < total else ""
    return text(values) + part


def facts(run: Run, baseline: Run | None) -> str:
    """Judge models, repeats, cost, latency, drift and the lock."""
    judges: dict[str, set[str]] = {}
    for s in run.scores:
        if s.judge_id:
            judges.setdefault(s.metric, set()).add(s.judge_id)
    lock = run.lock
    judged = lock.get("judges")
    locked = judged if isinstance(judged, dict) else {}
    models = []
    for metric, ids in sorted(judges.items()):
        seen = locked.get(metric, {}).get("models") or []
        answered = f"; model(s) that answered: {', '.join(map(str, seen))}" if seen else ""
        models.append(f"{metric}: {', '.join(sorted(ids))}{answered}")
    total = len(run.samples)
    latency = [s.latency_ms for s in run.samples if s.latency_ms is not None]
    cost = [s.cost_usd for s in run.samples if s.cost_usd is not None]
    repeats = max((s.run_idx + 1 for s in run.samples), default=0)
    rows = [
        ("Run", run.id + (f" ({run.name})" if run.name else "")),
        ("Created", f"{run.created_at:%Y-%m-%d %H:%M} UTC"),
        ("Finished", "yes" if run.complete else "no: missing samples count as invalid"),
        ("Samples", f"{total}, up to {repeats} repeat(s) per case"),
        ("App errors", str(sum(s.error is not None for s in run.samples))),
        ("Judges", "; ".join(models) or "no judge"),
        ("Judge calls", MISSING if run.judge_calls is None else str(run.judge_calls)),
        (
            "Judge cost",
            number(run.judge_cost_usd, ".4f") + " USD" * (run.judge_cost_usd is not None),
        ),
        ("App cost", _known(cost, total, lambda v: f"{sum(v):.4f} USD")),
        (
            "App latency",
            _known(latency, total, lambda v: f"median {median(v):.0f} ms, worst {max(v):.0f} ms"),
        ),
    ]
    if baseline:
        rows.append(("Baseline run", f"{baseline.id}, {baseline.created_at:%Y-%m-%d %H:%M} UTC"))
    drift = run.drift_warnings
    if drift is None:
        rows.append(("Judge drift", f"{MISSING} (no earlier eval.lock to compare with)"))
    else:
        rows.append(("Judge drift", "; ".join(drift) or "none found against eval.lock"))
    dataset = lock.get("dataset")
    if isinstance(dataset, dict):
        digest = str(dataset.get("sha256", ""))[:12]
        rows.append(("eval.lock dataset", f"{dataset.get('cases')} cases, sha256 {digest}"))
    if isinstance(lock.get("metrics"), dict):
        kinds = [
            f"{name} ({d.get('kind')}, version {d.get('version')})" if isinstance(d, dict) else name
            for name, d in sorted(lock["metrics"].items())
        ]
        rows.append(("eval.lock metrics", ", ".join(kinds)))
    if "canary" in lock:
        rows.append(("eval.lock canary", "recorded" if lock["canary"] else "not checked"))
    if not lock:
        rows.append(("eval.lock", MISSING))
    body = "".join(f'<tr><th scope="row">{k}</th><td>{esc(v)}</td></tr>' for k, v in rows)
    return (
        f'<table class="facts">{body}</table>'
        f"<p class=muted>“{MISSING}” means just that; it is not zero and not a pass.</p>"
    )

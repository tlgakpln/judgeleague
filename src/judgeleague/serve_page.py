"""The first page of judgeleague serve: the owl's verdict, every metric and the list of runs."""

import base64
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from judgeleague.core.report_types import RunComparison, TrustReport
from judgeleague.core.types import Run, RunSummary
from judgeleague.html_report import _asset
from judgeleague.render import _headline
from judgeleague.report_assets.data import preview
from judgeleague.report_assets.sections import _joined
from judgeleague.report_assets.text import esc
from judgeleague.trust.collect import collect_scores, kinds_of, thresholds_for

_DOTS = 200  # cases shown one by one
_TONES = {"BROKE": "bad", "CRITICAL": "bad", "POSSIBLY BROKE": "bad"}
_CALM = {"NOT PROVEN": "warn", "UNKNOWN": "warn"}


@dataclass
class Overview:
    """What the page shows; shown is oldest first."""

    runs: Sequence[RunSummary]
    shown: Sequence[tuple[Run, Mapping[str, TrustReport]]] = ()
    comparison: RunComparison | None = None  # the newest finished run with the one before it
    names: tuple[str, str] = ("", "")
    pass_threshold: float | Mapping[str, float] | None = None


def _verdict(view: Overview) -> str:
    link = ""
    if view.comparison:
        first = _joined(_headline(view.comparison))[0]
        word, colon, text = first.partition(": ")
        if not colon:
            word, text = "NO CHANGE FOUND", first
        tone = _TONES.get(word) or _CALM.get(word, "")
        before, after = view.comparison.baseline_id, view.comparison.candidate_id
        link = (
            f'<a href="/compare?id={esc(after)}&amp;baseline={esc(before)}">See what changed</a> '
            f'<span class="muted">from {esc(view.names[0])} to {esc(view.names[1])}</span>'
        )
    elif view.runs:
        word, tone = "Nothing to compare yet", ""
        text = "Change your app and run the same cases again. Then I can tell you if it broke."
    else:
        word, tone = "No runs yet", ""
        text = "Run your cases with: judgeleague run"
    return (
        f'<div class="bench">{_asset("owl.svg")}<div class="says {tone}">'
        f"<strong>{esc(word)}</strong><p>{esc(text)}</p>{link}</div></div>"
    )


def _label(run: Run) -> str:
    """The name, or the time: ids of one day start alike and would be cut off to the same text."""
    return run.name or f"{run.created_at.astimezone():%m-%d %H:%M:%S}"


def _run(run: Run, report: TrustReport | None, newest: bool) -> str:
    name = esc(_label(run))
    marks, value, words = "", "-", "no score"
    if report and report.mean is not None:
        value, words = f"{report.mean:.2f}", f"mean {report.mean:.2f}"
        if report.ci_low is not None and report.ci_high is not None:
            low, high = report.ci_low, report.ci_high
            marks = f'<i style="left:{low:.1%};width:{high - low:.1%}"></i>'
            words += f", 95% interval {low:.2f} to {high:.2f}"
        marks += f'<em style="left:{report.mean:.1%}"></em>'
    return (
        f'<div class="run{" new" if newest else ""}"><a href="/run?id={esc(run.id)}">{name}</a>'
        f'<div class="axis" role="img" aria-label="{words}" title="{words}">{marks}</div>'
        f"<b>{value}</b></div>"
    )


def _cases(run: Run, metric: str, view: Overview) -> str:
    scored = collect_scores(run).get(metric)
    if not scored:
        return ""
    threshold = thresholds_for([metric], _only(view.pass_threshold, metric), kinds_of(run))[metric]
    cases = {case.id: case for case in run.cases}
    dots, passed, judged = [], 0, 0
    for case_id, entry in scored.items():
        good = all(v >= threshold for v in entry.values)
        state = "none" if not entry.values else "" if good else "fail"
        judged += bool(entry.values)
        passed += state == ""
        label = {"none": "no score", "fail": "failed", "": "passed"}[state]
        text = f"{case_id}: {label}. {preview(cases.get(case_id))}"
        dots.append(f'<li class="{state}" title="{esc(text)}"></li>')
    more = f" First {_DOTS} shown." if len(dots) > _DOTS else ""
    return (
        f"<div><p><b>{passed} of {judged}</b> cases pass in {esc(_label(run))}.{more}</p>"
        f'<ul class="cases" aria-hidden="true">{"".join(dots[:_DOTS])}</ul></div>'
    )


def _only(
    threshold: float | Mapping[str, float] | None, metric: str
) -> float | Mapping[str, float] | None:
    if isinstance(threshold, Mapping):
        return {k: v for k, v in threshold.items() if k == metric}
    return threshold


def _metrics(view: Overview) -> str:
    out = ""
    for metric in dict.fromkeys(m for _, reports in view.shown for m in reports):
        having = [(run, reports[metric]) for run, reports in view.shown if metric in reports]
        newest = having[-1][0]
        rows = "".join(_run(run, report, run is newest) for run, report in having)
        out += (
            f'<section class="metric"><h2>{esc(metric)}</h2>'
            '<p class="muted">Dot: mean score. Band: where the true mean may lie (95%).</p>'
            f'<div>{rows}<div class="scale muted"><span>0</span><span>1</span></div></div>'
            f"{_cases(newest, metric, view)}</section>"
        )
    return out


def _docket(runs: Sequence[RunSummary]) -> str:
    if not runs:
        return ""
    pick = len(runs) > 1
    rows = ""
    for i, run in enumerate(runs):
        name = esc(run.name or run.id)
        radios = "".join(
            f'<td class="pick"><input type="radio" name="{key}" value="{esc(run.id)}" '
            f'aria-label="{word}: {name}"{" checked" if i == chosen else ""}></td>'
            for key, word, chosen in (("baseline", "Before", 1), ("id", "After", 0))
        )
        when = esc(f"{run.created_at.astimezone():%Y-%m-%d %H:%M}")
        state = "" if run.complete else " (unfinished)"
        rows += (
            f"<tr>{radios if pick else ''}"
            f'<td><a href="/run?id={esc(run.id)}">{name}</a>{state}</td>'
            f"<td>{when}</td><td>{run.n_samples}</td></tr>"
        )
    heads = '<th class="pick">Before</th><th class="pick">After</th>' if pick else ""
    button = "<button>Did it break?</button>" if pick else ""
    return (
        f'<form class="docket" action="/compare"><h2>Runs</h2><div class="scroll"><table>'
        f"<thead><tr>{heads}<th>Run</th><th>Created</th><th>Answers</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>{button}</form>"
    )


def overview_html(view: Overview) -> str:
    css = _asset("serve.css")
    digest = base64.b64encode(hashlib.sha256(css.encode()).digest()).decode()
    # Positions in the chart are style attributes, which a hash cannot cover.
    policy = (
        f"default-src 'none'; style-src 'sha256-{digest}'; style-src-attr 'unsafe-inline'; "
        "img-src data:; base-uri 'none'; form-action 'self'"
    )
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<link rel="icon" href="data:,">\n<title>JudgeLeague</title>\n'
        f"<style>{css}</style>\n</head>\n<body>\n<h1>judge<b>league</b></h1>\n<main>"
        f"{_verdict(view)}{_metrics(view)}{_docket(view.runs)}</main>\n</body>\n</html>\n"
    )

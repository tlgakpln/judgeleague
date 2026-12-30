"""One self-contained HTML file about a run: no server, no external request."""

import base64
import hashlib
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

from judgeleague.comparison import compare
from judgeleague.core.report_types import MetricCheck, RunComparison, TrustReport
from judgeleague.core.types import Run
from judgeleague.render_trust import check_lines
from judgeleague.report_assets.data import Media, case_data, has_content
from judgeleague.report_assets.sections import comparison_section, facts, headline, metrics
from judgeleague.report_assets.text import esc, script_json
from judgeleague.trust.report import trust_report

_CASES = """<div id="cases-app" hidden>
<div class="filters" role="group" aria-label="Filter cases"></div>
<div class="tools">
<label>Search <input type="search" id="search" autocomplete="off"></label>
<label>Sort <select id="sort"></select></label>
</div>
<p id="status" role="status"></p>
<ol id="cases"></ol>
<div class="pages"><button type="button" id="prev">Previous</button>
<span id="page"></span><button type="button" id="next">Next</button></div>
</div>
<noscript><p>The case list needs JavaScript; everything above does not.</p></noscript>"""


def _asset(name: str) -> str:
    return (files("judgeleague.report_assets") / name).read_text(encoding="utf-8")


def _hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def _section(anchor: str, title: str, body: str) -> str:
    return f'<section aria-labelledby="{anchor}"><h2 id="{anchor}">{title}</h2>{body}</section>'


def to_html(
    run: Run,
    *,
    baseline: Run | None = None,
    reports: Sequence[TrustReport] | None = None,
    comparison: RunComparison | None = None,
    checks: Sequence[MetricCheck] = (),
    title: str | None = None,
    pass_threshold: float | Mapping[str, float] | None = None,
    include_content: bool = True,
    media: Media | None = None,
) -> str:
    """The report of a run as one HTML document, compared with `baseline` if one is given.

    include_content=False leaves out inputs, outputs, contexts, steps, metadata and score
    reasons, so that the file can be shared. media(attachment) gives the address on this server
    at which an image or recording can be shown (judgeleague serve); a file on disk has none.
    """
    if comparison is None and baseline is not None:
        comparison = compare(baseline, run, pass_threshold=pass_threshold)
    if comparison is not None and comparison.candidate_id != run.id:
        raise ValueError(f"the comparison is about run {comparison.candidate_id}, not {run.id}")
    if reports is None:
        reports = trust_report(run, checks=checks, pass_threshold=pass_threshold)
    cases = case_data(run, baseline, comparison, pass_threshold, include_content, media)

    notes = []
    if not include_content:
        notes.append("Inputs, outputs, contexts, steps and reasons were left out of this file.")
    elif not has_content(run):
        notes.append("This run is a baseline file: it holds scores, no inputs or outputs.")
    if include_content and baseline is not None and not has_content(baseline):
        notes.append(
            "The baseline is a baseline file: it holds scores, so its outputs cannot be shown."
        )
    note = "".join(f'<p class="note">{text}</p>' for text in notes)

    body = _section("broke", "Did it break, or is it chance?", headline(reports, comparison) + note)
    body += _section("trust", "Metrics", metrics(reports))
    if comparison is not None:
        where = {run_id: (i, cases[i].get("p", "")) for i, run_id in _ids(run)}
        body += _section("compare", "Before and after", comparison_section(comparison, where))
    if checks:
        text = esc("\n".join(check_lines(checks)))
        body += _section("tests", "Metric tests", f"<pre>{text}</pre>")
    body += _section("list", f"Cases ({len(cases)})", _CASES)
    body += _section("facts", "About this run", facts(run, baseline))

    css, js = _asset("report.css"), _asset("report.js")
    own = " 'self'" if media else ""
    home = '<a href="/">' + _asset("owl.svg") + "</a>" if media else _asset("owl.svg")
    policy = (
        f"default-src 'none'; style-src {_hash(css)}; script-src {_hash(js)}; "
        f"img-src data:{own}; {'media-src' + own + '; ' if media else ''}"
        "base-uri 'none'; form-action 'none'"
    )
    heading = esc(title or run.name or f"Run {run.id}")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="referrer" content="no-referrer">\n'
        f'<link rel="icon" href="data:,">\n<title>{heading} · JudgeLeague</title>\n'
        f"<style>{css}</style>\n</head>\n<body>\n<header>{home}<div><p>JudgeLeague report</p>"
        f"<h1>{heading}</h1></div></header>\n<main>{body}</main>\n"
        f'<script type="application/json" id="data">{script_json({"cases": cases})}</script>\n'
        f"<script>{js}</script>\n</body>\n</html>\n"
    )


def _ids(run: Run) -> list[tuple[int, str]]:
    """Position of every case in the case list, which follows the same order."""
    ids = dict.fromkeys([c.id for c in run.cases])
    ids |= dict.fromkeys(s.test_case_id for s in sorted(run.samples, key=lambda s: s.run_idx))
    return list(enumerate(ids))


def save_html(run: Run, path: str | Path, **options: Any) -> Path:
    """Write to_html(run, **options) to `path` and return it."""
    text = to_html(run, **options)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path

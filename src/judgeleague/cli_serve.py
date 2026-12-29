"""judgeleague serve: browse the stored runs in a browser, on this machine only."""

# Heavy modules are imported inside the functions, so that --help starts quickly.
import webbrowser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, app, guarded, say, settings, store_path

CHART_RUNS = 12  # newest runs in the chart; each one is loaded

_CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
header{display:flex;align-items:center;gap:1rem}header svg{width:4.5rem;height:4.5rem}
h1{margin:0;font-size:1.9rem}h1 b{color:#6b52a3}header p{margin:0;opacity:.7}
.card{border:1px solid #8884;border-radius:12px;padding:.5rem 1.2rem 1rem;margin:1.2rem 0}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.4rem .6rem;
border-bottom:1px solid #8884}label{margin-right:1rem}
button,select{font:inherit;padding:.25rem .6rem}
.row{display:grid;grid-template-columns:10rem 1fr 8rem;gap:.8rem;align-items:center;margin:.45rem 0}
.row a{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.track{position:relative;height:1.3rem;background:#8883;border-radius:6px}
.bar{position:absolute;inset:0 auto 0 0;background:#8a70c4;border-radius:6px}
.whisker{position:absolute;top:50%;height:.6rem;margin-top:-.3rem;border:solid #ffb703;
border-width:0 2px;background:linear-gradient(#ffb703,#ffb703) center/100% 2px no-repeat}
small{opacity:.7}
@media(max-width:600px){.row{grid-template-columns:1fr auto}.track{grid-column:1/-1;order:3}}
@media(prefers-color-scheme:dark){body{background:#12101c;color:#f1edfa}a,h1 b{color:#a78bda}}"""


def _bar(run, report) -> str:
    """One run in the chart: its mean as a bar, the 95% interval as a line over it."""
    name = escape(run.name or run.id)
    link = f'<a href="/run?id={escape(run.id)}" title="{name}">{name}</a>'
    if report is None or report.mean is None:
        return f'<div class="row">{link}<div class="track"></div><small>no score</small></div>'
    shapes, range_ = f'<div class="bar" style="width:{report.mean:.1%}"></div>', ""
    if report.ci_low is not None and report.ci_high is not None:
        shapes += (
            f'<div class="whisker" style="left:{report.ci_low:.1%};'
            f'width:{report.ci_high - report.ci_low:.1%}"></div>'
        )
        range_ = f" <small>{report.ci_low:.2f}\u2013{report.ci_high:.2f}</small>"
    return (
        f'<div class="row">{link}<div class="track">{shapes}</div>'
        f"<span><b>{report.mean:.2f}</b>{range_}</span></div>"
    )


def _chart(scored: list) -> str:
    """One card per metric; `scored` holds (run, its reports by metric), oldest first."""
    metrics = dict.fromkeys(m for _, reports in scored for m in reports)
    return "".join(
        f'<section class="card"><h2>{escape(metric)}</h2>'
        + "".join(_bar(run, reports.get(metric)) for run, reports in scored)
        + "<small>Bar: mean score from 0 to 1. Line: 95% interval. Oldest run first.</small>"
        "</section>"
        for metric in metrics
    )


def _select(name: str, label: str, runs: list, chosen: int) -> str:
    options = "".join(
        f'<option value="{escape(r.id)}"{" selected" if i == chosen else ""}>'
        f"{escape(r.name or r.id)} ({escape(str(r.created_at)[:16])})</option>"
        for i, r in enumerate(runs)
    )
    return f'<label>{label} <select name="{name}">{options}</select></label>'


def _index(runs: list, scored: list) -> str:
    rows = "".join(
        f'<tr><td><a href="/run?id={escape(r.id)}">{escape(r.name or r.id)}</a></td>'
        f"<td>{escape(str(r.created_at)[:16])}</td><td>{r.n_samples}</td>"
        f"<td>{'finished' if r.complete else 'unfinished'}</td></tr>"
        for r in runs
    )
    body = "<p>No runs yet. Start with <code>judgeleague run</code>.</p>"
    if runs:
        body = (
            f"<table><tr><th>Run</th><th>Created</th><th>Samples</th><th></th></tr>{rows}</table>"
        )
    compare = ""
    if len(runs) > 1:
        compare = (
            '<h2>Did it get worse?</h2><form action="/compare">'
            f"{_select('baseline', 'Before', runs, 1)}{_select('id', 'After', runs, 0)}"
            "<button>Compare</button></form>"
        )
    owl = (files("judgeleague.report_assets") / "owl.svg").read_text(encoding="utf-8")
    if compare:
        compare = f'<section class="card">{compare}</section>'
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>JudgeLeague runs</title><style>{_CSS}</style><header>{owl}"
        "<div><h1>judge<b>league</b></h1><p>Did it break, or is it chance?</p></div></header>"
        f'{compare}{_chart(scored)}<section class="card"><h2>Runs</h2>{body}</section></html>'
    )


def _page(path: str, query: dict, config: Path) -> str | None:
    """The HTML for one address, or None. Only ids of stored runs are read, never files."""
    from judgeleague import cli_view
    from judgeleague.cli import _comparison
    from judgeleague.html_report import to_html
    from judgeleague.store import Store

    database = store_path(config)
    store = Store(database) if database.is_file() else None
    runs = store.list_runs() if store else []
    if path == "/":
        configured = settings(config)
        scored = []
        for summary in reversed(runs[:CHART_RUNS] if store else []):
            assert store
            run = store.get_run(summary.id)
            reports = cli_view.reports_of(run, configured) if run.scores else []
            scored.append((run, {r.metric: r for r in reports if r.segment is None}))
        return _index(runs, scored)
    known = {r.id for r in runs}
    wanted = [query.get(k, [""])[0] for k in ("id", "baseline")]
    if store is None or path not in ("/run", "/compare") or wanted[0] not in known:
        return None
    if path == "/compare" and wanted[1] not in known:
        return None
    configured = settings(config)
    run = store.get_run(wanted[0])
    baseline = store.get_run(wanted[1]) if path == "/compare" else None
    return to_html(
        run,
        baseline=baseline,
        comparison=_comparison(baseline, run, configured) if baseline else None,
        reports=cli_view.reports_of(run, configured),
        pass_threshold=cli_view.thresholds_of(run, configured),
    )


def make_server(config: Path, port: int) -> ThreadingHTTPServer:
    """A read-only server bound to this machine."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # A web site can point its own name at 127.0.0.1; answer only to local names.
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return self.send_error(403)
            url = urlsplit(self.path)
            try:
                page = _page(url.path, parse_qs(url.query), config)
            except Exception as error:  # shown to the local user instead of a dropped request
                return self.send_error(500, explain=str(error)[:500])
            if page is None:
                return self.send_error(404)
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


@app.command()
@guarded
def serve(
    config: ConfigOption = Path(CONFIG),
    port: Annotated[int, typer.Option(min=0, max=65535, help="Port on this machine.")] = 8765,
    open_it: Annotated[bool, typer.Option("--open/--no-open", help="Open in the browser.")] = True,
) -> None:
    """Browse the stored runs and compare them in a browser. Ctrl+C stops it."""
    settings(config)  # a broken configuration should fail now, not on the first page
    server = make_server(config, port)
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    say(f"serving on {address} (this machine only); Ctrl+C stops it")
    if open_it:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        say("stopped")
    finally:
        server.server_close()

"""judgeleague serve: browse the stored runs in a browser, on this machine only."""

# Heavy modules are imported inside the functions, so that --help starts quickly.
import webbrowser
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, app, guarded, say, settings, store_path

_CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:.4rem .6rem;
border-bottom:1px solid #ccc}label{margin-right:1rem}
@media(prefers-color-scheme:dark){body{background:#12101c;color:#f1edfa}a{color:#a78bda}}"""


def _select(name: str, label: str, runs: list, chosen: int) -> str:
    options = "".join(
        f'<option value="{escape(r.id)}"{" selected" if i == chosen else ""}>'
        f"{escape(r.name or r.id)} ({escape(str(r.created_at)[:16])})</option>"
        for i, r in enumerate(runs)
    )
    return f'<label>{label} <select name="{name}">{options}</select></label>'


def _index(runs: list) -> str:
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
    if len(runs) > 1:
        body += (
            '<h2>Did it get worse?</h2><form action="/compare">'
            f"{_select('baseline', 'Before', runs, 1)}{_select('id', 'After', runs, 0)}"
            "<button>Compare</button></form>"
        )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>JudgeLeague runs</title>'
        f"<style>{_CSS}</style><h1>Runs</h1>{body}</html>"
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
        return _index(runs)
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

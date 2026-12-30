"""judgeleague serve: browse the stored runs in a browser, on this machine only."""

# Heavy modules are imported inside the functions, so that --help starts quickly.
import functools
import hashlib
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, app, guarded, say, settings, store_path

_SHOWN = 12  # newest runs in the charts; each one is loaded
_HTML = "text/html; charset=utf-8"
# SVG is left out: it can hold scripts.
_MEDIA = {
    *("image/png", "image/jpeg", "image/gif", "image/webp"),
    *("audio/wav", "audio/x-wav", "audio/wave", "audio/mpeg", "audio/mp3", "audio/ogg"),
}


def _files(run) -> dict:
    """{key: attachment} of the local images and recordings that a stored run names."""
    found = [a for case in run.cases for a in case.attachments]
    for case in run.cases:
        parts = [] if isinstance(case.input, str) else [m.content for m in case.input]
        found += [
            p.attachment for c in parts if not isinstance(c, str) for p in c if p.type != "text"
        ]
    for sample in run.samples:
        found += [*sample.attachments, *(a for s in sample.steps or () for a in s.attachments)]
    return {
        hashlib.sha256(a.uri.encode()).hexdigest()[:20]: a
        for a in found
        if not a.is_remote and a.mime in _MEDIA
    }


def _media_of(runs):
    """For to_html(): the address of a file that one of these runs names and that still exists.

    A file that changed since the run gets none: it would show what was not judged.
    """
    from judgeleague.core.types import Attachment
    from judgeleague.providers.files import digest_attachment

    known = {
        a.uri: f"/media?id={run.id}&file={key}" for run in runs for key, a in _files(run).items()
    }

    @functools.cache  # many cases may share one large recording
    def unchanged(uri: str, sha256: str | None) -> bool:
        try:
            digest_attachment(Attachment(kind="data", uri=uri, mime="", sha256=sha256))
        except ValueError:  # gone or changed
            return False
        return True

    def address(item) -> str | None:
        found = known.get(item.uri)
        return found if found and unchanged(item.uri, item.sha256) else None

    return address


def _overview(store, runs, config: Path) -> str:
    from judgeleague import cli_view
    from judgeleague.cli import _comparison
    from judgeleague.serve_page import Overview, overview_html

    if not runs:
        return overview_html(Overview(runs))
    configured = settings(config)
    loaded = {r.id: store.get_run(r.id) for r in reversed(runs[:_SHOWN])}
    shown = []
    for run in loaded.values():
        reports = cli_view.reports_of(run, configured) if run.scores else []
        shown.append((run, {r.metric: r for r in reports if r.segment is None}))
    threshold = configured.thresholds if configured else {}
    view = Overview(runs, shown, pass_threshold=threshold)
    finished = [r for r in runs if r.complete]
    # Only a run of the same cases and metrics says whether the newest one broke something.
    same = [r for r in finished[1:] if r.config_hash == finished[0].config_hash]
    if same:
        after, before = (loaded.get(r.id) or store.get_run(r.id) for r in (finished[0], same[0]))
        view.comparison = _comparison(before, after, configured)
        view.names = (before.name or before.id, after.name or after.id)
    return overview_html(view)


def _page(path: str, query: dict, config: Path) -> tuple[bytes, str] | None:
    """(content, type) of one address, or None. Of the disk only stored runs and the images and
    recordings they name can be read."""
    from judgeleague import cli_view
    from judgeleague.cli import _comparison
    from judgeleague.html_report import to_html
    from judgeleague.store import Store

    database = store_path(config)
    store = Store(database) if database.is_file() else None
    runs = store.list_runs() if store else []
    if path == "/":
        return _overview(store, runs, config).encode(), _HTML
    wanted, before = (query.get(key, [""])[0] for key in ("id", "baseline"))
    known = {r.id for r in runs}
    if store is None or wanted not in known:
        return None
    if path == "/media":
        item = _files(store.get_run(wanted)).get(query.get("file", [""])[0])
        if item is None:
            return None
        data = Path(item.uri).read_bytes()
        if item.sha256 and hashlib.sha256(data).hexdigest() != item.sha256.lower():
            return None  # changed since the run
        return data, item.mime
    if path not in ("/run", "/compare") or (path == "/compare" and before not in known):
        return None
    configured = settings(config)
    run = store.get_run(wanted)
    baseline = store.get_run(before) if path == "/compare" else None
    page = to_html(
        run,
        baseline=baseline,
        comparison=_comparison(baseline, run, configured) if baseline else None,
        reports=cli_view.reports_of(run, configured),
        pass_threshold=cli_view.thresholds_of(run, configured),
        media=_media_of([run, baseline] if baseline else [run]),
    )
    return page.encode(), _HTML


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
                found = _page(url.path, parse_qs(url.query), config)
            except FileNotFoundError:
                return self.send_error(404)
            except Exception as error:  # shown to the local user instead of a dropped request
                return self.send_error(500, explain=str(error)[:500])
            if found is None:
                return self.send_error(404)
            data, mime = found
            self.send_response(200)
            self.send_header("Content-Type", mime)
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

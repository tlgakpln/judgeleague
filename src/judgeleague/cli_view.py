"""judgeleague view: a stored run as one HTML file."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
import re
import sys
import webbrowser
from pathlib import Path
from typing import Annotated

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, app, guarded, say, settings, store_path
from judgeleague.cli_calibrate import RunArgument

LARGE = 20_000_000  # bytes


def thresholds_of(run, configured):
    """The configured pass thresholds of the run's metrics."""
    names = {s.metric for s in run.scores}
    thresholds = configured.thresholds if configured else {}
    return {k: v for k, v in thresholds.items() if k in names} or 0.5


def reports_of(run, configured, labels=None):
    """trust_report() with the critical metrics and thresholds of the configuration."""
    from judgeleague.trust.report import trust_report

    names = {s.metric for s in run.scores}
    critical = [m for m in configured.critical if m in names] if configured else []
    thresholds = thresholds_of(run, configured)
    return trust_report(run, labels, critical=critical, pass_threshold=thresholds)


def write_report(run, path: Path, *, err: bool = False, **options) -> None:
    """Write the HTML report and say what the file holds."""
    from judgeleague.html_report import save_html

    save_html(run, path, **options)
    size = path.stat().st_size
    say(f"report written to {path}", err=err)
    if options.get("include_content", True):
        say("it contains the inputs and outputs; view --no-outputs leaves them out", err=err)
    if size > LARGE:
        say(f"it is large ({size / 1e6:.1f} MB) and may open slowly", err=err)


@app.command()
@guarded
def view(
    run: RunArgument,
    compare_to: Annotated[
        str | None, typer.Option(metavar="REF", help="Run or baseline file to compare with.")
    ] = None,
    labels: Annotated[
        Path | None, typer.Option(help="The filled labels file (CSV with id and label).")
    ] = None,
    metric: Annotated[
        str | None, typer.Option(help="Metric the labels are about, if the run has several.")
    ] = None,
    config: ConfigOption = Path(CONFIG),
    out: Annotated[
        Path | None,
        typer.Option(help="File to write; default .judgeleague/report-ID.html next to CONFIG."),
    ] = None,
    no_outputs: Annotated[
        bool,
        typer.Option(
            "--no-outputs",
            help="Leave out inputs, outputs, contexts, steps and reasons, to share the file.",
        ),
    ] = False,
    open_it: Annotated[
        bool | None,
        typer.Option("--open/--no-open", help="Open in the browser; default: only on a terminal."),
    ] = None,
) -> None:
    """Write one HTML file about RUN: what broke, how far to trust it, and every case."""
    from judgeleague.baseline import resolve_run
    from judgeleague.cli import _comparison
    from judgeleague.trust.labels import read_labels

    configured = settings(config)
    found = resolve_run(run, store_path(config))
    given = None
    if labels is not None:
        if metric is None:
            judged = sorted({s.metric for s in found.scores if s.judge_id})
            judged = judged or sorted({s.metric for s in found.scores})
            if len(judged) != 1:
                raise ValueError(f"name the metric of the labels with --metric: {judged}")
            metric = judged[0]
        given = {metric: read_labels(labels, found)}
    elif metric is not None:
        raise ValueError("--metric says what --labels are about; give both")
    baseline = resolve_run(compare_to, store_path(config)) if compare_to else None
    if out is None:
        name = re.sub(r"[^\w.-]", "_", found.id)[:80]  # a baseline file names its own run id
        out = config.parent / ".judgeleague" / f"report-{name}.html"
    write_report(
        found,
        out,
        baseline=baseline,
        comparison=_comparison(baseline, found, configured) if baseline else None,
        reports=reports_of(found, configured, given),
        pass_threshold=thresholds_of(found, configured),
        include_content=not no_outputs,
    )
    if sys.stdout.isatty() if open_it is None else open_it:
        webbrowser.open(out.resolve().as_uri())

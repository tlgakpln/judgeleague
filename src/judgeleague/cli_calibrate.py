"""judgeleague label, report and calibrate: human labels for a stored run."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
import asyncio
from pathlib import Path
from typing import Annotated

import typer

from judgeleague.cli_base import (
    CONFIG,
    ConfigOption,
    JsonOption,
    app,
    guarded,
    say,
    settings,
    store_path,
)

RunArgument = Annotated[
    str, typer.Argument(help="Run id, unique id prefix, run name, last or last~1.")
]
LabelsOption = Annotated[
    Path, typer.Option("--labels", help="The filled labels file (CSV with id and label).")
]


def _stored(ref: str, config: Path):
    from judgeleague.baseline import resolve_run

    return resolve_run(ref, store_path(config))


@app.command()
@guarded
def label(
    run: RunArgument,
    out: Annotated[Path, typer.Option(help="File to write.")] = Path("labels.csv"),
    n: Annotated[int, typer.Option("--n", min=1, help="Cases to draw.")] = 50,
    metric: Annotated[
        str | None, typer.Option(help="Draw among the cases this metric scored.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Another seed draws other cases.")] = 0,
    delimiter: Annotated[
        str, typer.Option(help='Column separator; many spreadsheets need ";".')
    ] = ",",
    config: ConfigOption = Path(CONFIG),
) -> None:
    """Draw random outputs of RUN into a file for a person to label.

    Fill the label column with pass/fail (or 1-5), from the top without skipping rows.
    If there are images, recordings or other files, an HTML page next to the file shows them.
    """
    from judgeleague.label_page import file_problem, label_page_html
    from judgeleague.trust.labels import draw_for_labeling, write_labels_file

    found = _stored(run, config)
    drawn = draw_for_labeling(found, n, seed=seed, metric=metric, check=file_problem)
    rows = [row for row, _ in drawn]
    page = out.with_suffix(".html") if any(files for _, files in drawn) else None
    if page:
        if out.suffix.lower() == ".html":
            raise ValueError(f"{out} is the name of the page; give --out another suffix, like .csv")
        if page.exists():
            raise ValueError(f"{page} already exists; choose another name")
        text = label_page_html(drawn, out.name)
    write_labels_file(rows, out, delimiter=delimiter)
    say(f"wrote {len(rows)} outputs of run {found.id} to {out}")
    if page:
        page.write_bytes(text.encode("utf-8"))
        say(f"to see and hear the files of each row, open {page}")
    say("fill the label column (pass/fail or 1-5) from the top, without skipping rows, then:")
    say(f"  judgeleague report {found.id} --labels {out}")
    if bad := sum(any(problem for *_, problem in files) for _, files in drawn):
        say(f"warning: {bad} row(s) have a file that is missing or changed since the run", err=True)


@app.command()
@guarded
def report(
    run: RunArgument,
    labels: Annotated[
        Path | None, typer.Option(help="The filled labels file (CSV with id and label).")
    ] = None,
    metric: Annotated[
        str | None, typer.Option(help="Metric the labels are about, if the run has several.")
    ] = None,
    config: ConfigOption = Path(CONFIG),
    as_json: JsonOption = False,
) -> None:
    """The trust report of a stored RUN; with labels, also the corrected score."""
    from judgeleague.render import safe, to_json, to_text
    from judgeleague.trust.collect import unmeasured
    from judgeleague.trust.labels import read_labels
    from judgeleague.trust.report import trust_report

    found = _stored(run, config)
    configured = settings(config)
    names = sorted({s.metric for s in found.scores})
    given = None
    if labels is not None:
        if metric is None:
            judged = sorted({s.metric for s in found.scores if s.judge_id}) or names
            if len(judged) != 1:
                raise ValueError(f"name the metric of the labels with --metric: {judged}")
            metric = judged[0]
        given = {metric: read_labels(labels, found)}
    elif metric is not None:
        raise ValueError("--metric says what --labels are about; give both")
    critical = [m for m in configured.critical if m in names] if configured else []
    thresholds = configured.thresholds if configured else {}
    reports = trust_report(
        found,
        given,
        critical=critical,
        pass_threshold={k: v for k, v in thresholds.items() if k in names},
    )
    typer.echo(to_json(reports) if as_json else to_text(reports).rstrip("\n"))
    dead = unmeasured(found)
    for name, missing in dead.items():
        say(f"could not measure {safe(name)}: {missing} invalid scores", err=True)
    if any(r.critical_failed for r in reports):
        raise typer.Exit(1)
    if dead:
        raise typer.Exit(3)


@app.command()
@guarded
def calibrate(
    run: RunArgument,
    labels: LabelsOption,
    metric: Annotated[
        list[str] | None,
        typer.Option(help="Judge metric of CONFIG to compare; default: all of them."),
    ] = None,
    seed: Annotated[int, typer.Option(help="How the labels are split.")] = 0,
    max_cost: Annotated[float | None, typer.Option(help="Stop at this cost in USD.")] = None,
    config: ConfigOption = Path(CONFIG),
    as_json: JsonOption = False,
) -> None:
    """Which judge metric of CONFIG agrees best with your labels on the outputs of RUN?

    The app is not called; every judge scores the labelled outputs.
    """
    from judgeleague.config import load_config
    from judgeleague.render import to_json, to_text
    from judgeleague.trust.calibration import acalibrate
    from judgeleague.trust.labels import read_labels

    configured = load_config(config)
    found = _stored(run, config)
    given = read_labels(labels, found)
    metrics, providers = configured.build_metrics()
    judges = {m.name: m for m in metrics if m.judge_id is not None}
    if unknown := sorted(set(metric or []) - set(judges)):
        raise ValueError(f"{config} has no judge metric {unknown}; it has: {sorted(judges)}")
    judges = {name: judges[name] for name in metric or judges}
    if not judges:
        raise ValueError(f"{config} defines no judge metric")
    known = {k: v for k, v in configured.thresholds.items() if k in judges}
    say(f"{len(judges)} judge(s) x {len(given)} labelled item(s)", err=True)

    async def score():
        try:
            return await acalibrate(
                found,
                given,
                judges,
                pass_threshold=known,
                seed=seed,
                concurrency=configured.concurrency,
                max_cost_usd=configured.max_cost_usd if max_cost is None else max_cost,
            )
        finally:
            for provider in providers:
                await provider.aclose()

    result = asyncio.run(score())
    typer.echo(to_json(result) if as_json else to_text(result).rstrip("\n"))

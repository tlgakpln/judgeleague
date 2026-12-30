"""judgeleague audit: the trust report of a results file made by any tool."""

# Heavy modules are imported inside the command, so that --help starts quickly.
import asyncio
import json
from pathlib import Path
from typing import Annotated, cast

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


def _pairs(items: list[str] | None, option: str, form: str) -> dict[str, str]:
    """{left: right} of repeated LEFT=RIGHT options."""
    result = {}
    for item in items or []:
        left, separator, right = item.partition("=")
        if not separator or not left or not right:
            raise ValueError(f"{option} needs {form}, not {item!r}")
        if left in result:
            raise ValueError(f"{option} is given twice for {left!r}")
        result[left] = right
    return result


def _scale(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    try:
        low, high = (float(part) for part in text.split(":"))
    except ValueError:
        raise ValueError(f"--scale needs LOW:HIGH such as 1:5, not {text!r}") from None
    return low, high


def _read_as(run) -> str:
    """Which columns were read as what."""
    from judgeleague.render import safe as _safe

    read = run.lock["import"]
    lines = [
        f"read {read['file']}: {len(run.samples)} rows, {len(run.cases)} cases "
        f"(format {read['format']})"
    ]
    lines += [f"  {field}: column {column}" for field, column in read["columns"].items()]
    for metric in read["scores"]:
        judge = read["judges"].get(metric, read["judge"])
        lines.append(
            f"  score {metric}: column {metric} ({f'judge {judge}' if judge else 'no judge'})"
        )
    lines += [f"  human labels of {m}: column {c}" for m, c in read["labels"].items()]
    lines += [f"  note: {note}" for note in read["notes"]]
    return "\n".join(_safe(line) for line in lines)


def _rejudge(run, configured):
    """The run scored again with the metrics of the configuration."""
    from judgeleague.rejudging import arejudge

    metrics, judges = configured.build_metrics()

    async def score():
        try:
            return await arejudge(
                run,
                metrics,
                concurrency=configured.concurrency,
                max_cost_usd=configured.max_cost_usd,
            )
        finally:
            for provider in judges:
                await provider.aclose()

    return asyncio.run(score())


@app.command()
@guarded
def audit(
    file: Annotated[Path, typer.Argument(help="Results: .csv, .jsonl or .json, one row per run.")],
    score: Annotated[
        list[str] | None,
        typer.Option(metavar="COL", help="Score column; default: numeric columns within 0-1."),
    ] = None,
    label: Annotated[
        list[str] | None,
        typer.Option(
            metavar="METRIC=COL",
            help="Column of human labels for a metric; some rows, drawn at random, are enough.",
        ),
    ] = None,
    column: Annotated[
        list[str] | None,
        typer.Option(metavar="COL=FIELD", help="Column that holds input, output, id, ..."),
    ] = None,
    judge: Annotated[str | None, typer.Option(help="Name of the judge that scored.")] = None,
    no_judge: Annotated[
        bool, typer.Option("--no-judge", help="Code computed the scores, no model did.")
    ] = False,
    format: Annotated[
        str, typer.Option(help="auto, csv, jsonl, json, ragas, deepeval, langfuse or phoenix.")
    ] = "auto",
    scale: Annotated[
        str | None, typer.Option(metavar="LOW:HIGH", help="Scale of the scores, such as 1:5.")
    ] = None,
    encoding: Annotated[str, typer.Option(help="Encoding of the file.")] = "utf-8-sig",
    by: Annotated[str | None, typer.Option(metavar="KEY", help="Report per value of KEY.")] = None,
    critical: Annotated[
        list[str] | None, typer.Option(metavar="METRIC", help="One violation fails.")
    ] = None,
    compare_to: Annotated[
        Path | None,
        typer.Option(metavar="FILE", help="Older results of the same cases, paired by id."),
    ] = None,
    rejudge: Annotated[
        bool, typer.Option("--rejudge", help="Score again with the metrics of --config.")
    ] = False,
    config: ConfigOption = Path(CONFIG),
    save: Annotated[bool, typer.Option("--save", help="Store the results as a run.")] = False,
    as_json: JsonOption = False,
) -> None:
    """How far can the scores in FILE be trusted?"""
    from judgeleague.render import safe as _safe

    try:
        if judge is not None and no_judge:
            raise ValueError("give --judge or --no-judge, not both")
        if rejudge and (score or judge or no_judge or scale):
            raise ValueError("--rejudge makes new scores: no --score, --judge or --scale")
        options = {
            "format": format,
            "scores": [] if rejudge else score or None,
            "columns": _pairs(column, "--column", "COL=FIELD"),
            "encoding": encoding,
            "scale": _scale(scale),
            "judge": False if no_judge else judge,
        }
        labels = _pairs(label, "--label", "METRIC=COL")
        code = _audit(
            file, options, labels, by, critical or [], compare_to, rejudge, config, save, as_json
        )
    except ValueError as error:  # column names and values come from the file
        raise ValueError(_safe(str(error))) from None
    if code:
        raise typer.Exit(code)


def _audit(file, options, label_columns, by, critical, compare_to, rejudge, config, save, as_json):
    from judgeleague.cli import _failed, _unmeasured_baseline
    from judgeleague.comparison import compare
    from judgeleague.config import load_config
    from judgeleague.importers import load_results
    from judgeleague.render import pass_rates_text, to_json, to_text
    from judgeleague.render import safe as _safe
    from judgeleague.store import Store
    from judgeleague.trust.collect import _MAX_INVALID, pass_rates
    from judgeleague.trust.report import trust_report

    configured = load_config(config) if rejudge else settings(config)
    run, labels = load_results(file, labels=label_columns, **options)
    say(_read_as(run), err=as_json)
    old = None
    if compare_to:
        old, _ = load_results(compare_to, **options)
        say(_read_as(old), err=as_json)
        if "row" in (run.lock["import"]["ids"], old.lock["import"]["ids"]):
            raise ValueError("--compare-to pairs cases by id: the files need an id or input column")
    if rejudge:
        run = _rejudge(run, configured)
        old = _rejudge(old, configured) if old else None

    names = {s.metric for s in run.scores}
    # Traces bring their human annotations along; after --rejudge only these metrics exist.
    labels = {m: v for m, v in labels.items() if m in names or m in label_columns}
    thresholds, minimum = {}, {}
    if configured:
        thresholds = {k: v for k, v in configured.thresholds.items() if k in names}
        minimum = {k: v for k, v in configured.min_pass_rates.items() if k in names}
        critical = [*critical, *(m for m in configured.critical if m in names - set(critical))]
        if thresholds or minimum or critical:
            say(f"thresholds and critical metrics also come from {config}", err=True)
    reports = trust_report(run, labels or None, critical=critical, by=by, pass_threshold=thresholds)
    rates = []
    if minimum:
        found = pass_rates(run, min_pass_rate=minimum, pass_threshold=thresholds)
        rates = [r for r in found if r.metric in minimum and not r.ok]
    comparison = None
    if old:
        both = names & {s.metric for s in old.scores}
        comparison = compare(
            old,
            run,
            critical=[m for m in critical if m in both],
            pass_threshold={k: v for k, v in thresholds.items() if k in both},
        )

    failed = bool(rates) or any(r.critical_failed for r in reports)
    code = 1 if failed or (comparison and _failed(comparison)) else 0
    for report in reports:
        if report.n_unscored and not report.n_samples:  # this segment was never scored
            continue
        missing = report.n_invalid or 0
        if report.n == 0 or missing > _MAX_INVALID * cast(int, report.n_samples):
            say(f"could not measure {_safe(report.metric)}: {missing} invalid scores", err=True)
            code = code or 3
    if comparison and not any(m.n for m in comparison.metrics):
        say("could not compare: no case was scored in both files", err=True)
        code = code or 3
    if comparison and _unmeasured_baseline(comparison, old, str(compare_to)):
        code = code or 3

    saved = None
    if save:
        saved = store_path(config)
        Store(saved).save_run(run)
    if as_json:
        payload = {
            "kind": "audit",
            "version": 1,
            "exit_code": code,
            "run_id": run.id if saved else None,
            "source": run.lock["import"],
            "reports": json.loads(to_json(reports))["reports"],
            "below_min_pass_rate": [r.model_dump(mode="json") for r in rates],
            "comparison": json.loads(to_json(comparison)) if comparison else None,
        }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        say(f"\n{to_text(reports, compared=comparison is not None)}")
        if rates:
            say("\n" + pass_rates_text(rates))
        if comparison:
            say(f"\nCompared with {compare_to.name}:\n{to_text(comparison)}")
    if saved:
        say(
            f"saved as run {run.id} in {saved} (human labels are not stored; see "
            "judgeleague label and report)",
            err=True,
        )
    return code

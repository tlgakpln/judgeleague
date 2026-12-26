"""judgeleague rejudge and check: score a stored run again, and test its metrics."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated, Any, cast

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, JsonOption, app, guarded, say
from judgeleague.cli_calibrate import RunArgument

_MetricOption = Annotated[
    list[str] | None,
    typer.Option("--metric", help="Metric of CONFIG, repeatable; default: all of them."),
]
_CostOption = Annotated[float | None, typer.Option(help="Stop at this cost in USD.")]


def _load(config: Path, ref: str, names: list[str] | None):
    """(configuration, stored run, the chosen metrics, their providers)."""
    from judgeleague.baseline import resolve_run
    from judgeleague.config import load_config
    from judgeleague.metrics import available_metrics

    configured = load_config(config)
    found = resolve_run(ref, configured.store_path)
    # Custom metrics are registered by the app's module.
    if configured.app.target and {m.kind for m in configured.metrics} - set(available_metrics()):
        with redirect_stdout(sys.stderr):
            configured.build_app()
    metrics, providers = configured.build_metrics()
    known = {m.name: m for m in metrics}
    if unknown := sorted(set(names or []) - set(known)):
        raise ValueError(f"{config} has no metric {unknown}; it has: {', '.join(known)}")
    return configured, found, [known[name] for name in names or known], providers


async def _closing(work, providers):
    try:
        return await work
    finally:
        for provider in providers:
            await provider.aclose()


@app.command()
@guarded
def rejudge(
    run: RunArgument,
    metric: _MetricOption = None,
    max_cost: _CostOption = None,
    config: ConfigOption = Path(CONFIG),
    as_json: JsonOption = False,
) -> None:
    """Score the stored outputs of RUN with the metrics of CONFIG, as a new run.

    The app is not called. Sample ids are kept, so human labels of RUN still apply.
    """
    from judgeleague.cli import _MAX_INVALID
    from judgeleague.rejudging import arejudge
    from judgeleague.render import pass_rates_text, to_json, to_text
    from judgeleague.trust.collect import pass_rates
    from judgeleague.trust.report import trust_report

    configured, found, metrics, providers = _load(config, run, metric)
    judged = any(m.judge_id is not None for m in metrics)
    limit = configured.max_cost_usd if max_cost is None else max_cost
    work = arejudge(
        found,
        metrics,
        concurrency=configured.concurrency,
        store=configured.store_path,
        max_cost_usd=limit if judged else None,
    )
    result = asyncio.run(_closing(work, providers))

    names = {s.metric for s in result.scores}
    thresholds = {k: v for k, v in configured.thresholds.items() if k in names} or 0.5
    critical = [m for m in configured.critical if m in names]
    reports = trust_report(result, critical=critical, pass_threshold=thresholds)
    minimum = {k: v for k, v in configured.min_pass_rates.items() if k in names}
    rates = []
    if minimum:
        below = pass_rates(result, min_pass_rate=minimum, pass_threshold=thresholds)
        rates = [r for r in below if r.metric in minimum and not r.ok]
    code = 1 if rates or any(r.critical_failed for r in reports) else 0
    for report in reports:
        missing = report.n_invalid or 0
        if report.n == 0 or missing > _MAX_INVALID * cast(int, report.n_samples):
            say(f"could not measure {report.metric}: {missing} invalid scores", err=True)
            code = code or 3

    if as_json:
        payload = {
            "kind": "rejudge",
            "version": 1,
            "run_id": result.id,
            "rejudged_from": found.id,
            "exit_code": code,
            "reports": json.loads(to_json(reports))["reports"],
            "below_min_pass_rate": [r.model_dump(mode="json") for r in rates],
        }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        say(f"run {result.id} (scored again from {found.id})\n\n{to_text(reports)}")
        if rates:
            say("\n" + pass_rates_text(rates))
    if code:
        raise typer.Exit(code)


@app.command()
@guarded
def check(
    run: RunArgument,
    metric: _MetricOption = None,
    perturbation: Annotated[
        list[str] | None,
        typer.Option(
            help="Change to try, repeatable. For a rubric or custom metric it must lower "
            "the score (controls excepted)."
        ),
    ] = None,
    n: Annotated[int, typer.Option("--n", min=1, help="Good outputs to damage.")] = 30,
    seed: Annotated[int, typer.Option(help="Another seed draws other outputs.")] = 0,
    max_cost: _CostOption = None,
    config: ConfigOption = Path(CONFIG),
    as_json: JsonOption = False,
) -> None:
    """Do the metrics of CONFIG notice errors put into outputs of RUN they scored as good?

    The app is not called. Exit 1: some error is noticed too rarely; 3: not measured.
    """
    from judgeleague.render_trust import check_lines
    from judgeleague.trust.perturb import acheck_metric, estimate_check

    configured, found, metrics, providers = _load(config, run, metric)
    scored = {s.metric for s in found.scores}
    if metric is None:
        if left := [m.name for m in metrics if m.name not in scored]:
            say(f"not in the run, so not tested: {', '.join(left)}", err=True)
        metrics = [m for m in metrics if m.name in scored]
        if not metrics:
            raise ValueError(f"run {found.id} has no scores of any metric of {config}")
    thresholds = {k: v for k, v in configured.thresholds.items() if k in scored} or 0.5
    options: dict[str, Any] = {
        "perturbations": perturbation,
        "n": n,
        "seed": seed,
        "pass_threshold": thresholds,
    }
    calls = estimate_check(found, metrics, **options)
    say(f"{len(metrics)} metric(s): {calls} judge calls, repair calls not counted", err=True)
    work = acheck_metric(
        found,
        metrics,
        **options,
        max_cost_usd=configured.max_cost_usd if max_cost is None else max_cost,
        concurrency=configured.concurrency,
    )
    checks = asyncio.run(_closing(work, providers))

    code = 1 if any(c.weak for c in checks) else 0
    for result in checks:
        if not result.measured:
            say(f"could not measure {result.metric}", err=True)
            code = code or 3
    if as_json:
        payload = {
            "kind": "metric_check",
            "version": 1,
            "run_id": found.id,
            "exit_code": code,
            "checks": [c.model_dump(mode="json") for c in checks],
        }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        say("\n".join(check_lines(checks)))
    if code:
        raise typer.Exit(code)

"""The judgeleague command: run and compare; the other commands have their own modules."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
import asyncio
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated

import typer
from typer.core import TyperCommand

from judgeleague import (
    cli_audit,
    cli_calibrate,
    cli_check,
    cli_serve,
    cli_synth,
    cli_tools,
    cli_view,
)
from judgeleague.cli_base import (
    BASELINE,
    CONFIG,
    ConfigOption,
    JsonOption,
    app,
    guarded,
    say,
    settings,
    store_path,
)

__all__ = [
    "app",
    "cli_audit",
    "cli_calibrate",
    "cli_check",
    "cli_serve",
    "cli_synth",
    "cli_tools",
    "cli_view",
]


def _comparison(baseline, candidate, configured):
    """compare() with the critical metrics and thresholds of the configuration."""
    from judgeleague.comparison import compare

    names = {s.metric for s in baseline.scores} | {s.metric for s in candidate.scores}
    critical = [m for m in configured.critical if m in names] if configured else []
    thresholds = configured.thresholds if configured else {}
    thresholds = {k: v for k, v in thresholds.items() if k in names}
    return compare(baseline, candidate, critical=critical, pass_threshold=thresholds)


def _failed(comparison) -> bool:
    """A proven regression, a critical violation or an exceeded limit."""
    return any(m.verdict == "worse" or m.critical_violations for m in comparison.metrics) or bool(
        comparison.latency.exceeded or comparison.cost.exceeded
    )


def _compared(comparison) -> bool:
    """Whether at least one case was scored in both runs, on any metric."""
    return any(m.n for m in comparison.metrics)


def _unmeasured_baseline(comparison, baseline, ref: str) -> list[str]:
    """Say which of the compared metrics the baseline side could not measure; name them."""
    from judgeleague.baseline import from_file
    from judgeleague.render import safe
    from judgeleague.trust.collect import unmeasured

    shared = {m.metric for m in comparison.metrics}
    found = {m: n for m, n in unmeasured(baseline).items() if m in shared}
    where, advice = safe(ref), ""
    if from_file(baseline):
        where, advice = "the baseline", "; write a new baseline"
    for metric, missing in found.items():
        name = safe(metric)
        say(f"could not measure {name} in {where}: {missing} invalid scores{advice}", err=True)
    return list(found)


class _RunCommand(TyperCommand):
    def parse_args(self, ctx, args):
        """Let --save-baseline be given without a path."""
        args = list(args)
        for i in range(len(args) - 1, -1, -1):
            if args[i] == "--save-baseline" and (i + 1 == len(args) or args[i + 1].startswith("-")):
                args.insert(i + 1, "")
        return super().parse_args(ctx, args)


def _progress(done: int, total: int, cost: float | None) -> None:
    spent = "" if cost is None else f", ${cost:.4f}"
    end = "\n" if done == total else ""
    print(f"\r{done}/{total} samples{spent}", end=end, file=sys.stderr, flush=True)


@app.command(cls=_RunCommand)
@guarded
def run(
    config: Annotated[Path, typer.Argument(help="Configuration file.")] = Path(CONFIG),
    name: Annotated[str | None, typer.Option(help="Name of the run.")] = None,
    repeats: Annotated[int | None, typer.Option(min=1, help="App runs per case.")] = None,
    resume: Annotated[str | None, typer.Option(metavar="ID", help="Continue a run.")] = None,
    max_cost: Annotated[float | None, typer.Option(help="Stop at this cost in USD.")] = None,
    update_lock: Annotated[bool, typer.Option("--update-lock", help="Rewrite eval.lock.")] = False,
    canary: Annotated[bool, typer.Option("--canary", help="Check judges for drift.")] = False,
    tag: Annotated[
        list[str] | None,
        typer.Option(metavar="KEY=VALUE", help="Only cases with this metadata; no eval.lock."),
    ] = None,
    compare_to: Annotated[
        str | None,
        typer.Option(metavar="REF", help="Compare with a run or baseline file (see compare)."),
    ] = None,
    save_baseline: Annotated[
        str | None,
        typer.Option(
            metavar="[PATH]", help=f"Write a baseline file; default {BASELINE} next to CONFIG."
        ),
    ] = None,
    html: Annotated[Path | None, typer.Option(help="Also write an HTML report.")] = None,
    as_json: JsonOption = False,
) -> None:
    """Evaluate the app of CONFIG and print how far the scores can be trusted."""
    from judgeleague.baseline import resolve_run
    from judgeleague.baseline import save_baseline as write_baseline
    from judgeleague.config import load_config
    from judgeleague.pipeline import aevaluate, estimate
    from judgeleague.render import pass_rates_text, to_json, to_text
    from judgeleague.trust.collect import pass_rates, unmeasured
    from judgeleague.trust.report import trust_report

    if tag and (update_lock or save_baseline is not None):
        raise ValueError("--tag runs part of the dataset: no --update-lock or --save-baseline")
    configured = load_config(config)
    cases = configured.load_cases()
    for item in tag or []:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"--tag needs key=value, not {item!r}")
        cases = [
            c for c in cases if key in c.metadata and value == _tag_text(c.metadata[key])
        ]  # fmt: skip
    if not cases:
        raise ValueError(f"no case matches {' and '.join(tag or [])}")
    # Found before the run, so that "last" means the run before this one.
    baseline = resolve_run(compare_to, configured.store_path) if compare_to else None
    with redirect_stdout(sys.stderr):  # the app's own output must not mix with ours
        target, app_providers = configured.build_app()
        metrics, judges = configured.build_metrics()
    repeats = repeats or configured.repeats
    planned = estimate(cases, metrics, repeats)
    calls = planned["judge_calls"]
    say(
        f"{len(cases)} cases x {repeats} repeat(s): {planned['app_calls']} app calls, "
        f"{f'at least {calls}' if calls else 'no'} judge calls",
        err=as_json,
    )

    async def evaluate():
        try:
            return await aevaluate(
                cases,
                target,
                metrics,
                repeats=repeats,
                name=name,
                concurrency=configured.concurrency,
                timeout=configured.timeout,
                store=configured.store_path,
                lock=None if tag else configured.lock_path,
                update_lock=update_lock,
                resume=resume,
                max_cost_usd=configured.max_cost_usd if max_cost is None else max_cost,
                on_progress=_progress if sys.stderr.isatty() else None,
                canary=canary,
            )
        finally:
            for provider in [*app_providers, *judges]:
                await provider.aclose()

    with redirect_stdout(sys.stderr):
        result = asyncio.run(evaluate())

    thresholds = configured.thresholds
    reports = trust_report(result, critical=configured.critical, pass_threshold=thresholds)
    minimum = configured.min_pass_rates
    rates = []
    if minimum:
        found = pass_rates(result, min_pass_rate=minimum, pass_threshold=thresholds)
        rates = [r for r in found if r.metric in minimum and not r.ok]
    comparison = _comparison(baseline, result, configured) if baseline else None
    failed = bool(rates) or any(r.critical_failed for r in reports)
    failed = failed or bool(comparison and _failed(comparison))
    code = 1 if failed else 0
    dead = unmeasured(result)
    for metric, missing in dead.items():
        say(f"could not measure {metric}: {missing} invalid scores", err=True)
        bad = (s.reason for s in result.scores if s.metric == metric and s.value is None)
        if why := next(filter(None, bad), None):
            say(f"  the first one: {why[:300]}", err=True)
        code = code or 3
    nothing_compared = comparison is not None and not _compared(comparison)
    if nothing_compared:
        say(f"could not compare with {compare_to}: no case was scored in both runs", err=True)
        code = code or 3
    unsound = _unmeasured_baseline(comparison, baseline, str(compare_to)) if comparison else []
    if unsound:
        code = code or 3

    if as_json:
        payload = {
            "kind": "run",
            "version": 1,
            "run_id": result.id,
            "exit_code": code,
            "estimate": planned,
            "reports": json.loads(to_json(reports))["reports"],
            "below_min_pass_rate": [r.model_dump(mode="json") for r in rates],
            "comparison": json.loads(to_json(comparison)) if comparison else None,
        }
        typer.echo(json.dumps(payload, indent=2, allow_nan=False))
    else:
        say(f"run {result.id}\n\n{to_text(reports, compared=comparison is not None)}")
        if rates:
            say("\n" + pass_rates_text(rates))
        if comparison:
            say(f"\nCompared with {comparison.baseline_id}:\n{to_text(comparison)}")
    if save_baseline is not None:
        path = Path(save_baseline) if save_baseline else config.parent / BASELINE
        if dead:
            say(
                f"baseline not saved: could not measure {', '.join(dead)}; see the first "
                "error above. Fix the cause, or remove a metric that cannot work "
                "from the configuration",
                err=True,
            )
        elif nothing_compared:
            say(
                f"baseline not saved: nothing could be compared with {compare_to}; to replace it "
                "on purpose, leave out --compare-to",
                err=True,
            )
        elif unsound:
            say(
                f"baseline not saved: {compare_to} could not be measured for "
                f"{', '.join(unsound)}; to replace it on purpose, leave out --compare-to",
                err=True,
            )
        elif comparison and any(m.verdict == "worse" for m in comparison.metrics):
            say(f"baseline not saved: the run is worse than {compare_to}", err=True)
        else:
            write_baseline(result, path)
            say(f"baseline saved to {path}", err=True)
    if html:
        cli_view.write_report(
            result,
            html,
            err=as_json,
            baseline=baseline,
            comparison=comparison,
            reports=reports,
            pass_threshold=cli_view.thresholds_of(result, configured),
        )
    if code:
        raise typer.Exit(code)


def _tag_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


@app.command()
@guarded
def compare(
    baseline: Annotated[str, typer.Argument(help="Run or baseline file to compare against.")],
    candidate: Annotated[str, typer.Argument(help="Run or baseline file to judge.")],
    config: ConfigOption = Path(CONFIG),
    html: Annotated[Path | None, typer.Option(help="Also write an HTML report.")] = None,
    as_json: JsonOption = False,
) -> None:
    """Did CANDIDATE get worse than BASELINE, or is it chance?

    Each is a run id, a unique id prefix, a run name (its latest run), last, last~1, or the
    path of a baseline file.
    """
    from judgeleague.baseline import resolve_run
    from judgeleague.render import safe, to_json, to_text
    from judgeleague.trust.collect import unmeasured

    configured = settings(config)
    runs = [resolve_run(ref, store_path(config)) for ref in (baseline, candidate)]
    result = _comparison(runs[0], runs[1], configured)
    typer.echo(to_json(result) if as_json else to_text(result).rstrip("\n"))
    if html:
        cli_view.write_report(
            runs[1],
            html,
            err=as_json,
            baseline=runs[0],
            comparison=result,
            reports=cli_view.reports_of(runs[1], configured),
            pass_threshold=cli_view.thresholds_of(runs[1], configured),
        )
    shared = {m.metric for m in result.metrics}
    dead = {m: n for m, n in unmeasured(runs[1]).items() if m in shared}
    for metric, missing in dead.items():
        say(f"could not measure {safe(metric)}: {missing} invalid scores", err=True)
    old = _unmeasured_baseline(result, runs[0], baseline)
    if _failed(result):
        raise typer.Exit(1)
    if not _compared(result):
        say("could not compare: no case was scored in both runs", err=True)
        raise typer.Exit(3)
    if dead or old:
        raise typer.Exit(3)

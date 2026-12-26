"""pytest plugin: assert_eval() fails a test on a violation, a low pass rate or a regression."""

# Only pytest and the standard library here: this module loads with every pytest start.
import textwrap
import warnings
from pathlib import Path
from typing import Any, cast

import pytest

_UPDATE = "--judgeleague-update-baseline"
_MAX_INVALID = 0.1
_configs: list[pytest.Config] = []  # a stack: pytester runs pytest inside pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        _UPDATE,
        action="store_true",
        help="judgeleague: rewrite assert_eval() baseline files instead of comparing with them",
    )


def pytest_configure(config: pytest.Config) -> None:
    _configs.append(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    if config in _configs:
        _configs.remove(config)


def _listed(items: list[str]) -> str:
    more = f" and {len(items) - 8} more" if len(items) > 8 else ""
    return ", ".join(items[:8]) + more


def _unmeasured(run) -> dict[str, str]:
    """{metric: message} for metrics with too many invalid or missing scores."""
    from judgeleague.trust.collect import collect_scores

    reasons = {s.metric: s.reason for s in reversed(run.scores) if s.value is None and s.reason}
    found = {}
    for metric, cases in collect_scores(run).items():
        slots = [value for case in cases.values() for value in case.slots]
        missing = sum(value is None for value in slots)
        if missing > _MAX_INVALID * len(slots):
            why = f"; first reason: {reasons[metric]}" if metric in reasons else ""
            found[metric] = f"{metric}: {missing} of {len(slots)} scores are invalid{why}"
    return found


def _regressions(run, path: Path, critical, pass_threshold, skip) -> list[str]:
    """Lines for proven regressions against the baseline; warns about what is not proven."""
    from judgeleague.baseline import load_baseline
    from judgeleague.comparison import compare
    from judgeleague.render_base import safe

    scored = {s.metric for s in run.scores}
    before = load_baseline(path)
    shared = scored & {s.metric for s in before.scores}
    thresholds = pass_threshold
    if isinstance(pass_threshold, dict):
        thresholds = {k: v for k, v in pass_threshold.items() if k in shared}
    result = compare(
        before,
        run,
        critical=[name for name in critical if name in shared],
        pass_threshold=thresholds,
    )
    for note in result.warnings:
        _warn(f"baseline {path.name}: {note}")
    for name in sorted(scored - shared):
        _warn(f"baseline {path.name} has no metric {name}: it was not compared")
    if not any(item.n for item in result.metrics):
        _warn(f"baseline {path.name}: nothing could be compared")
    lines = []
    for item in result.metrics:
        if item.metric in skip:
            continue
        if item.verdict == "worse":
            cases = [
                (f'{c.case_id} "{safe(c.input_start)}"' if c.input_start else c.case_id)
                + f" ({c.passed_before}/{c.runs_before} -> {c.passed_after}/{c.runs_after})"
                for c in item.regressed
            ]
            text = (
                f"WORSE THAN BASELINE: {item.metric} {item.mean_baseline:.2f} -> "
                f"{item.mean_candidate:.2f}, chance does not explain it; worse: {_listed(cases)}"
            )
            lines.append(textwrap.fill(text, 100, subsequent_indent="  ", break_on_hyphens=False))
        elif item.verdict == "inconclusive" and item.regressed:
            _warn(
                f"{item.metric}: inconclusive against the baseline; {len(item.regressed)} case(s) "
                "got worse, which could be chance."
            )
    return lines


def _warn(message: str) -> None:
    warnings.warn(pytest.PytestWarning(f"judgeleague: {message}"), stacklevel=3)


def assert_eval(
    dataset=None,
    app=None,
    metrics=None,
    *,
    run=None,
    baseline: str | Path | None = None,
    min_pass_rate=None,
    critical=(),
    pass_threshold=None,
    **evaluate_options: Any,
):
    """Evaluate the app (or take a finished `run`) and fail the test if it is not good enough.

    Fails on a violation of a `critical` metric, a case below `min_pass_rate` (a number, or
    {metric: number}), a proven regression against the `baseline` file (relative to the pytest
    root folder), or more than 10% invalid scores. evaluate_options go to evaluate(), which
    here writes no eval.lock unless lock= is given. Returns the run.
    """
    __tracebackhide__ = True
    from judgeleague.baseline import save_baseline
    from judgeleague.pipeline import BudgetExceededError, evaluate
    from judgeleague.render import pass_rates_text
    from judgeleague.trust.collect import PASS_THRESHOLD, pass_rates
    from judgeleague.trust.report import trust_report

    if run is None:
        if dataset is None or app is None or metrics is None:
            raise ValueError("assert_eval needs dataset, app and metrics, or run=")
        try:
            options: dict[str, Any] = {"lock": None, **evaluate_options}
            run = evaluate(dataset, app, metrics, **options)
        except BudgetExceededError as error:
            pytest.fail(f"judgeleague could not measure the app: {error}", pytrace=False)
    elif (dataset, app, metrics) != (None, None, None) or evaluate_options:
        raise ValueError("give either run= or dataset, app, metrics and evaluate options")

    threshold = PASS_THRESHOLD if pass_threshold is None else pass_threshold
    critical = [critical] if isinstance(critical, str) else list(critical)
    unmeasured = _unmeasured(run)
    broken = []
    reports = trust_report(run, critical=critical, pass_threshold=threshold)
    for report in reports:
        if report.critical_failed:
            broken.append(
                f"CRITICAL: {report.metric} violated in {report.violations} of {report.n} "
                f"cases: {_listed(cast(list[str], report.violating_cases))}"
            )
    if min_pass_rate is not None:
        rates = pass_rates(run, min_pass_rate=min_pass_rate, pass_threshold=threshold)
        checked = min_pass_rate if isinstance(min_pass_rate, dict) else None
        rates = [
            r
            for r in rates
            if r.metric not in unmeasured and (checked is None or r.metric in checked)
        ]
        broken += pass_rates_text(rates).splitlines()
    config = _configs[-1] if _configs else None
    update = config is not None and config.getoption(_UPDATE, default=False)
    if baseline is not None:
        path = Path(baseline)
        if config is not None and not path.is_absolute():
            path = config.rootpath / path
        if update and unmeasured:
            _warn(f"baseline {path.name} was not rewritten: the run could not be measured")
        elif update:
            save_baseline(run, path)
        elif not path.exists():
            _warn(f"no baseline at {path}; create it with: pytest {_UPDATE}")
        else:
            broken += _regressions(run, path, critical, threshold, unmeasured)

    message = []
    if broken:
        message += [f"judgeleague: the app failed the evaluation (run {run.id})", *broken]
    if unmeasured:
        message += [
            f"judgeleague could not measure the app (run {run.id}); this does not say that it "
            "got worse:",
            *unmeasured.values(),
        ]
    if message:
        pytest.fail("\n".join(message), pytrace=False)
    return run


@pytest.fixture(name="assert_eval")
def _assert_eval_fixture():
    """judgeleague's assert_eval()."""
    return assert_eval

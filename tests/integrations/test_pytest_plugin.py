"""Tests of the pytest plugin, run through pytest itself."""

# pytester unloads what an inner run imported first, and numpy cannot be loaded twice.
import numpy  # noqa: F401
import pytest

from judgeleague import Contains, ExactMatch, TestCase, evaluate
from judgeleague.baseline import save_baseline
from judgeleague.core.types import Run, Sample, Score

TEST = """
from judgeleague import Contains, ExactMatch, TestCase

CASES = [TestCase(id=f"c{i}", input=f"q{i}", expected=f"c{i}") for i in range(10)]
BROKEN = {broken}


def app(case):
    if (BROKEN == "crash" and case.id != "c0") or (BROKEN == "first" and case.id == "c0"):
        raise RuntimeError("boom")
    return "no" if BROKEN == "all" or (BROKEN is True and case.id != "c0") else case.id


def test_app(assert_eval):
    assert_eval(CASES, app, [{metrics}], store=None, baseline="base.json", {extra})
"""


def _run(pytester, broken="False", extra="", args=(), metrics="ExactMatch()"):
    body = TEST.replace("{broken}", broken).replace("{extra}", extra)
    pytester.makepyfile(test_app=body.replace("{metrics}", metrics))
    for cached in pytester.path.glob("__pycache__/*"):
        cached.unlink()
    return pytester.runpytest(*args, "-p", "no:cacheprovider")


@pytest.fixture(autouse=True)
def _no_bytecode(monkeypatch):
    monkeypatch.setattr("sys.dont_write_bytecode", True)


def test_missing_baseline_warns_then_update_writes_it(pytester):
    result = _run(pytester)
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*create it with: pytest --judgeleague-update-baseline*"])
    _run(pytester, args=["--judgeleague-update-baseline"]).assert_outcomes(passed=1)
    assert (pytester.path / "base.json").exists()
    _run(pytester).assert_outcomes(passed=1)  # unchanged: nothing to warn about


def test_proven_regression_fails(pytester):
    _run(pytester, args=["--judgeleague-update-baseline"])
    result = _run(pytester, broken="True")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        ["*the app failed the evaluation*", "WORSE THAN BASELINE: exact 1.00 -> 0.10*"]
    )


def test_min_pass_rate_and_critical(pytester):
    result = _run(pytester, broken="True", extra="min_pass_rate=1.0, critical=['exact']")
    result.assert_outcomes(failed=1, warnings=1)
    result.stdout.fnmatch_lines(
        ["CRITICAL: exact violated in 9 of 10 cases*", "BELOW MINIMUM PASS RATE: exact*"]
    )


def test_invalid_scores_read_as_not_measured(pytester):
    _run(pytester, args=["--judgeleague-update-baseline"])
    result = _run(pytester, broken="'crash'", extra="min_pass_rate=1.0")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        ["*could not measure the app*does not say that it got worse*", "exact: 9 of 10*boom*"]
    )
    result.stdout.no_fnmatch_line("*WORSE THAN BASELINE*")
    result.stdout.no_fnmatch_line("*BELOW MINIMUM*")


def test_finished_run_can_be_given(pytester):
    pytester.makepyfile(
        """
        from judgeleague import ExactMatch, TestCase, evaluate
        from judgeleague.integrations.pytest_plugin import assert_eval

        def test_run():
            cases = [TestCase(id="a", input="q", expected="a")]
            run = evaluate(cases, lambda c: "a", [ExactMatch()], store=None, lock=None)
            assert assert_eval(run=run, min_pass_rate=1) is run
        """
    )
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=1)


def _baseline(pytester, ids=None, metrics=(ExactMatch,), app=lambda case: case.expected):
    """Write base.json as another state of the test would have: other ids, metrics or app."""
    ids = ids or [f"c{i}" for i in range(10)]
    cases = [TestCase(id=name, input=f"q{i}", expected=f"c{i}") for i, name in enumerate(ids)]
    run = evaluate(cases, app, [metric() for metric in metrics], store=None, lock=None)
    save_baseline(run, pytester.path / "base.json")


def _said(result) -> str:
    return " ".join(result.stdout.str().split())  # the failure text is wrapped


def _crash(case):
    raise RuntimeError("boom")


def _crash_on_first(case):
    if case.id == "c0":
        raise RuntimeError("boom")
    return case.expected


OTHER = [f"x{i}" for i in range(10)]
ONE_SHARED = ["c0", *OTHER[1:]]


@pytest.mark.parametrize(
    "baseline, broken, reason",
    [
        ({"ids": OTHER}, "'all'", "no case is in both the baseline and this run"),
        ({"metrics": (Contains,)}, "False", "no metric is in both the baseline and this run"),
        ({"app": _crash}, "False", "no shared case has a valid score in the baseline"),
        # 19 of 20 baseline scores are valid, the only shared case is not
        (
            {"ids": ["c0", *(f"x{i}" for i in range(19))], "app": _crash_on_first},
            "False",
            "no shared case has a valid score in the baseline",
        ),
        ({"ids": ONE_SHARED}, "'first'", "no case has a valid score in both"),
    ],
)
def test_a_baseline_with_nothing_to_compare_fails(pytester, baseline, broken, reason):
    _baseline(pytester, **baseline)

    result = _run(pytester, broken=broken)

    result.assert_outcomes(failed=1)
    said = _said(result)
    assert f"judgeleague could not compare with baseline base.json: {reason}" in said
    assert "does not say that the app got worse" in said
    assert "pytest --judgeleague-update-baseline" in said
    assert "the app failed the evaluation" not in said
    _run(pytester, args=["--judgeleague-update-baseline"]).assert_outcomes(passed=1)
    _run(pytester).assert_outcomes(passed=1)


def test_an_unmeasured_run_is_reported_once(pytester):
    _baseline(pytester, ids=OTHER)

    result = _run(pytester, broken="'crash'")

    result.assert_outcomes(failed=1)
    assert "could not measure the app" in _said(result)
    assert "could not compare with baseline" not in _said(result)


@pytest.mark.parametrize(
    "baseline, warning",
    [
        (
            {"ids": ONE_SHARED},
            "9 of 10 cases are not in the baseline; 9 baseline cases were not run",
        ),
        ({"ids": [f"c{i}" for i in range(11)]}, "1 baseline case was not run"),
        (
            {"metrics": (ExactMatch, Contains)},
            "metric contains is in the baseline but was not run",
        ),
    ],
)
def test_a_partial_comparison_passes_with_a_warning(pytester, baseline, warning):
    _baseline(pytester, **baseline)

    result = _run(pytester)

    result.assert_outcomes(passed=1, warnings=1)
    assert f"judgeleague: baseline base.json: {warning}" in _said(result)


SHARED = """
from judgeleague import ExactMatch, TestCase


def check(assert_eval, name):
    cases = [TestCase(id=f"{name}{i}", input=f"q{i}", expected="yes") for i in range(5)]
    assert_eval(cases, lambda case: "yes", [ExactMatch()], store=None, baseline="base.json")


def test_first(assert_eval):
    check(assert_eval, "a")


def test_second(assert_eval):
    check(assert_eval, "b")
"""


def test_two_tests_that_share_a_baseline_file_are_told_so(pytester):
    pytester.makepyfile(test_shared=SHARED)
    written = pytester.runpytest("--judgeleague-update-baseline", "-p", "no:cacheprovider")
    written.assert_outcomes(passed=2, warnings=1)
    assert "baseline base.json was already written in this session" in _said(written)

    result = pytester.runpytest("-p", "no:cacheprovider")

    result.assert_outcomes(passed=1, failed=1, warnings=1)
    result.stdout.fnmatch_lines(["*_ test_first _*"])
    assert "If another test writes this file, give each test its own." in _said(result)


def test_two_baseline_files_are_written_without_a_warning(pytester):
    pytester.makepyfile(test_own=SHARED.replace('"base.json"', 'f"{name}.json"'))

    result = pytester.runpytest("--judgeleague-update-baseline", "-p", "no:cacheprovider")

    result.assert_outcomes(passed=2)


def test_shared_traces_that_were_never_scored_are_not_valid_scores(pytester):
    ids = ["c0", "x1"]
    old = Run(
        id="traces",
        config_hash="c",
        cases=[TestCase(id=name, input=f"q{i}", expected=f"c{i}") for i, name in enumerate(ids)],
        samples=[Sample(test_case_id=name) for name in ids],
        scores=[Score(sample_id="x1:0", metric="exact", value=1)],
        lock={"import": {"sparse": True}},
    )
    save_baseline(old, pytester.path / "base.json")

    result = _run(pytester)

    result.assert_outcomes(failed=1)
    assert "base.json: no shared case has a valid score in the baseline" in _said(result)


def _two_metric_baseline(pytester, ids, invalid):
    """base.json with exact and contains, the first `invalid` contains scores unreadable."""
    cases = [TestCase(id=name, input=f"q{i}", expected=f"c{i}") for i, name in enumerate(ids)]
    metrics = [ExactMatch(), Contains()]
    old = evaluate(cases, lambda case: case.expected, metrics, store=None, lock=None)
    dead = {f"{name}:0" for name in ids[:invalid]}
    change = {"value": None, "status": "invalid"}
    scores = [
        s.model_copy(update=change) if s.metric == "contains" and s.sample_id in dead else s
        for s in old.scores
    ]
    save_baseline(old.model_copy(update={"scores": scores}), pytester.path / "base.json")


def test_a_metric_that_could_not_be_compared_is_named(pytester):
    _two_metric_baseline(pytester, ["c0", *(f"x{i}" for i in range(19))], invalid=1)

    result = _run(pytester, metrics="ExactMatch(), Contains()")

    result.assert_outcomes(passed=1)
    said = _said(result)
    assert "base.json: metric contains: no shared case has a valid score in both; it was" in said
    assert "metric exact: no shared case" not in said


UNMEASURED = "base.json: it could not measure contains (9 invalid scores), so a regression there"


@pytest.mark.parametrize("broken, regression", [("False", False), ("'all'", True)])
def test_an_unmeasured_baseline_fails(pytester, broken, regression):
    _two_metric_baseline(pytester, [f"c{i}" for i in range(10)], invalid=9)

    result = _run(pytester, broken=broken, metrics="ExactMatch(), Contains()")

    result.assert_outcomes(failed=1)
    said = _said(result)
    assert f"judgeleague cannot rely on baseline {UNMEASURED}" in said
    assert "does not say that the app got worse" not in said
    assert ("WORSE THAN BASELINE: exact" in said) == regression
    assert ("the app failed the evaluation" in said) == regression


def test_an_unmeasured_run_hides_an_unmeasured_baseline(pytester):
    _two_metric_baseline(pytester, [f"c{i}" for i in range(10)], invalid=9)

    result = _run(pytester, broken="'crash'", metrics="ExactMatch(), Contains()")

    result.assert_outcomes(failed=1)
    assert "could not measure the app" in _said(result)
    assert "cannot rely on baseline" not in _said(result)

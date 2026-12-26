"""Tests of the pytest plugin, run through pytest itself."""

# pytester unloads what an inner run imported first, and numpy cannot be loaded twice.
import numpy  # noqa: F401
import pytest

TEST = """
from judgeleague import ExactMatch, TestCase

CASES = [TestCase(id=f"c{i}", input=f"q{i}", expected=f"c{i}") for i in range(10)]
BROKEN = {broken}


def app(case):
    if BROKEN == "crash" and case.id != "c0":
        raise RuntimeError("boom")
    return "no" if BROKEN and case.id != "c0" else case.id


def test_app(assert_eval):
    assert_eval(CASES, app, [ExactMatch()], store=None, baseline="base.json", {extra})
"""


def _run(pytester, broken="False", extra="", args=()):
    pytester.makepyfile(test_app=TEST.replace("{broken}", broken).replace("{extra}", extra))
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

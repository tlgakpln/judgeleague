"""Tests for the single-file HTML report."""

import base64
import hashlib
import json
import re
from html.parser import HTMLParser

import pytest
from typer.testing import CliRunner

from judgeleague import save_html, to_html
from judgeleague.baseline import load_baseline, save_baseline
from judgeleague.cli import app
from judgeleague.comparison import compare
from judgeleague.core.types import Attachment, Message, Run, Sample, Score, Step, TestCase
from judgeleague.render import _headline, to_json, to_text
from judgeleague.render_base import safe
from judgeleague.store import Store
from judgeleague.trust.perturb import check_metric

HOSTILE = "</script><img src=x onerror=alert(1)> \" onmouseover='x' \u202e \ud800 \x1b\u2028 &"
SECRET = "SECRET-CONTENT"


def _run(run_id="a", bad=0, n=12, text=SECRET, name=None):
    cases, samples, scores = [], [], []
    for i in range(n):
        cases.append(TestCase(id=f"c{i}", input=f"{text} question {i}", expected=text))
        sample = Sample(
            test_case_id=f"c{i}",
            output=text,
            retrieved_contexts=[text],
            steps=[Step(kind="message", content=text)],
            metadata={"k": text},
        )
        samples.append(sample)
        value = 0.0 if i < bad else 1.0
        scores.append(
            Score(sample_id=sample.id, metric="m", value=value, reason=text, judge_id="j:1")
        )
    return Run(id=run_id, name=name, config_hash="c", cases=cases, samples=samples, scores=scores)


class _Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.attributes, self.text, self.scripts = [], [], [], []
        self._script = False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes += [(tag, key, value) for key, value in attrs]
        self._script = tag == "script"
        if self._script:
            self.scripts.append("")

    def handle_endtag(self, tag):
        self._script = False

    def handle_data(self, data):
        if self._script:
            self.scripts[-1] += data
        else:
            self.text.append(data)


def _data(page):
    return json.loads(_Page(page).scripts[0])["cases"]


def test_hostile_text_stays_text():
    run = _run(text=HOSTILE, name=HOSTILE)
    run.cases[0].input = [Message(role="user", content=HOSTILE)]
    run.cases[1].attachments = [Attachment(kind="image", uri=f"C:/private/{HOSTILE}", mime=HOSTILE)]
    for score in run.scores:
        object.__setattr__(score, "metric", HOSTILE)
    page = to_html(run, baseline=run.model_copy(deep=True), title=HOSTILE)
    parsed = _Page(page)
    assert parsed.tags.count("script") == 2 and "img" not in parsed.tags
    assert not [a for a in parsed.attributes if a[1].startswith("on") or a[1] == "style"]
    assert len(parsed.scripts) == 2 and "<" not in parsed.scripts[0]
    page.encode("utf-8")
    for char in ("\u202e", "\x1b", "\u2028", "\ud800"):
        assert char not in page
    case = _data(page)[0]
    assert "⟨U+202E⟩" in case["runs"][0]["out"] and "</script>" in case["runs"][0]["out"]
    assert "private" not in page


def test_policy_allows_only_the_inline_parts():
    page = to_html(_run())
    policy = re.search(r'Content-Security-Policy" content="([^"]+)"', page)[1]
    assert policy.startswith("default-src 'none';") and "unsafe" not in policy
    for tag, directive in (("style", "style-src"), ("script", "script-src")):
        body = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)[1]
        digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        assert f"{directive} 'sha256-{digest}'" in policy
    assert not re.search(r"(https?:)?//[\w.-]+\.\w", page)
    assert "innerHTML" not in page and "@import" not in page and "url(" not in page


def test_headline_is_that_of_the_terminal():
    before, after = _run(), _run("b", bad=8)
    words = " ".join(_Page(to_html(after, baseline=before)).text)
    for line in _headline(compare(before, after)):
        assert line.strip() in words
    assert "BROKE:" in words
    assert "compare two runs for that" in to_html(after)


def test_cases_carry_flags_changes_and_both_outputs():
    before, after = _run(), _run("b", bad=3)
    case = _data(to_html(after, baseline=before))[0]
    assert case["f"] == ["worse", "failed"] and case["d"] == -1
    assert case["p"] == f"{SECRET} question 0"
    assert case["base"][0]["out"] == case["runs"][0]["out"] == SECRET


def test_without_outputs_nothing_of_the_content_is_in_the_file():
    before, after = _run(), _run("b", bad=3)
    after.samples[0].error = SECRET
    page = to_html(after, baseline=before, include_content=False)
    assert SECRET not in page and "were left out" in page
    assert _data(page)[0]["runs"][0]["err"] == "app call failed"
    assert _data(page)[0]["f"] == ["worse", "failed", "error"]


def test_baseline_file_has_no_outputs_and_says_so(tmp_path):
    before = load_baseline(save_baseline(_run(), tmp_path / "base.json"))
    page = to_html(_run("b", bad=3), baseline=before)
    assert "its outputs cannot be shown" in page
    old = _data(page)[0]["base"][0]
    assert "out" not in old and old["sc"][0][:3] == ["m", 1, 1.0]
    assert "it holds scores, no inputs" in to_html(before)
    # Hashed questions and files next to the mark change nothing.
    before.cases[0].metadata["questions"] = "sha256:0"
    assert "its outputs cannot be shown" in to_html(_run("b", bad=3), baseline=before)


def test_save_and_wrong_comparison(tmp_path):
    before, after = _run(), _run("b")
    path = save_html(after, tmp_path / "deep" / "r.html")
    assert path.read_bytes().startswith(b"<!doctype html>") and b"\r" not in path.read_bytes()
    with pytest.raises(ValueError, match="about run x"):
        to_html(before, comparison=compare(before, after).model_copy(update={"candidate_id": "x"}))


def test_metric_checks_are_text_and_json():
    from judgeleague.metrics import Contains

    run = _run()
    run.scores = [s.model_copy(update={"judge_id": None}) for s in run.scores]
    check = check_metric(run, [Contains(name="m")], n=5)[0]
    assert to_text(check) == to_text([check]) and safe(run.id) in to_text(check)
    assert json.loads(to_json([check]))["checks"][0]["metric"] == "m"
    assert "Metric tests" in to_html(run, checks=[check])


def test_view_and_html_options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    store = Store(tmp_path / ".judgeleague" / "runs.db")
    for run in (_run("run-a"), _run("run-b", bad=8)):
        store.save_run(run)

    def cli(*args, code=0):
        result = CliRunner().invoke(app, list(args))
        assert result.exit_code == code, (result.output, result.exception)
        return result.output

    out = cli("view", "run-b", "--compare-to", "run-a")
    default = tmp_path / ".judgeleague" / "report-run-b.html"
    assert "contains the inputs and outputs" in out and SECRET in default.read_text("utf-8")
    assert not opened  # not a terminal
    out = cli("view", "run-b", "--no-outputs", "--out", "share.html", "--open")
    assert "inputs and outputs" not in out and len(opened) == 1
    assert SECRET not in (tmp_path / "share.html").read_text("utf-8")
    cli("compare", "run-a", "run-b", "--html", "cmp.html", code=1)
    assert "BROKE:" in (tmp_path / "cmp.html").read_text("utf-8")
    cli("view", "run-b", "--metric", "m", code=2)

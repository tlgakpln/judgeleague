"""The quickstart example runs as documented, and the README shows its real output."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
QUICKSTART = ROOT / "examples" / "quickstart"
BASELINE = "judgeleague.baseline.json"
CLI = ("-c", "from judgeleague.cli import app; app()")


def _run(folder: Path, *args: str, change: str = "") -> subprocess.CompletedProcess:
    env = os.environ | {"BOT_CHANGE": change, "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, *args], cwd=folder, env=env, capture_output=True, encoding="utf-8"
    )


def _readme_outputs() -> list[str]:
    """The outputs that the README shows: a proven regression, then an unproven one."""
    readme = (ROOT / "README.md").read_text("utf-8")
    return re.findall(r"^```console\n(.*?)\n```$", readme, re.MULTILINE | re.DOTALL)


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory):
    """A copy of the example with a baseline of today's app."""
    folder = tmp_path_factory.mktemp("example") / "quickstart"
    skip = shutil.ignore_patterns(".judgeleague", "__pycache__", "eval.lock", BASELINE)
    shutil.copytree(QUICKSTART, folder, ignore=skip)
    saved = _run(folder, *CLI, "run", "--save-baseline")
    assert saved.returncode == 0, saved.stderr
    return folder


def test_friendly_change_is_inconclusive(quickstart):
    result = _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change="friendly")

    assert result.returncode == 0, result.stderr
    assert _readme_outputs()[1] in result.stdout


def test_concise_change_is_a_proven_regression_as_the_readme_shows(quickstart):
    result = _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change="concise")
    assert result.returncode == 1, result.stderr
    block = _readme_outputs()[0]
    assert block in result.stdout

    compared = _run(quickstart, *CLI, "compare", BASELINE, "last")
    assert compared.returncode == 1, compared.stderr
    assert block in compared.stdout


def test_the_quickstart_page_shows_real_output(quickstart):
    outputs = [_run(quickstart, *CLI, "run").stdout]
    for change in ("concise", "friendly"):
        outputs.append(
            _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change=change).stdout
        )
    page = (ROOT / "docs" / "quickstart.md").read_text("utf-8")

    for block in re.findall(r"^```text\n(.*?)^```$", page, re.MULTILINE | re.DOTALL):
        assert any(block.rstrip() in out for out in outputs), block


@pytest.mark.parametrize("change, code", [("", 0), ("friendly", 0), ("concise", 1)])
def test_quickstart_pytest_file(quickstart, change, code):
    result = _run(quickstart, "-m", "pytest", "-q", "-p", "no:cacheprovider", change=change)

    assert result.returncode == code, result.stdout + result.stderr
    assert ("WORSE THAN BASELINE" in result.stdout) == bool(code)


# Stands in for the judge of the README: calls a statement wrong if it is one of the bad answers.
README_JUDGE = """
import json
from judgeleague.core.types import Completion

class Judge:
    id = model = "fake:judge"

    async def complete(self, messages, *, repeat=0, **params):
        asked = str(messages)
        wrong = ("return shipping", "five bars", "order 215", "turns red")
        bad = any(text in asked for text in wrong)
        reply = {"reasoning": "r", "statements": [{"text": "a", "supported": not bad}]}
        if "exactly three bars" in asked:
            shown = sum(p.type == "image" for m in messages[1:] for p in m.content)
            answers = [{"index": n, "answer": "yes" if shown == 1 else "no"} for n in (1, 2)]
            reply = {"reasoning": "r", "answers": answers}
        if "does not promise a refund" in asked:
            reply = {"reasoning": "r", "verdict": "pass"}
        text = json.dumps(reply)
        return Completion(text=text, model=self.model, stop_reason="stop", latency_ms=1)

    async def aclose(self):
        pass
"""
README_APPS = """

def describe_image(case):
    return {"tallest": "The blue bar.", "count": "There are three bars."}[case.id]


def describe_video(case):
    return "It turns green after 4 seconds."


def draw(case):
    from judgeleague import Attachment

    return {"output": "", "attachments": [Attachment.from_path("chart.png")]}


def understand_call(case):
    return "The caller wants to cancel order 512."
"""


def test_the_readme_pytest_examples_run(tmp_path):
    pytest.importorskip("av")
    readme = (ROOT / "README.md").read_text("utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", readme, re.MULTILINE | re.DOTALL)
    names = ["my_app.py", "test_text.py", "test_images.py", "test_videos.py", "test_calls.py"]
    names.append("test_drawings.py")
    files = dict(zip(names, blocks, strict=True))
    [line] = re.findall(r"^```json\n(.*?)\n```$", readme, re.MULTILINE | re.DOTALL)
    (tmp_path / "dataset.jsonl").write_text(line, encoding="utf-8")
    (tmp_path / "fake_judge.py").write_text(README_JUDGE, encoding="utf-8")
    for name in ("chart.png", "light.mp4", "cancel.wav"):
        shutil.copy(ROOT / "examples" / "multimodal" / name, tmp_path)
    for name, code in files.items():
        code, changed = re.subn(r'^JUDGE = ".*$', "JUDGE = Judge()", code, flags=re.MULTILINE)
        head = "from fake_judge import Judge\n" if changed else ""
        (tmp_path / name).write_text(head + code, encoding="utf-8")
    good = files["my_app.py"] + README_APPS
    bad = good.replace('30 days.", "ret', '30 days. We also pay for return shipping.", "ret')
    bad = bad.replace("three bars", "five bars").replace("cancel order 512", "track order 215")
    bad = bad.replace("turns green", "turns red").replace(
        'from_path("chart.png")]', 'from_path("chart.png")] * 2'
    )

    (tmp_path / "my_app.py").write_text(good, encoding="utf-8")
    passed = _run(tmp_path, "-m", "pytest", "-q", "-p", "no:cacheprovider")
    (tmp_path / "my_app.py").write_text(bad, encoding="utf-8")
    failed = _run(tmp_path, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider")

    assert "5 passed" in passed.stdout, passed.stdout + passed.stderr
    assert "5 failed" in failed.stdout, failed.stdout + failed.stderr
    [shown] = re.findall(r"^BELOW MINIMUM[^`]*(?=\n```)", readme, re.MULTILINE)
    assert shown in failed.stdout


def test_the_readme_example_answer_is_real(monkeypatch):
    monkeypatch.syspath_prepend(str(QUICKSTART))
    from shop_bot import answer

    from judgeleague import TestCase

    readme = (ROOT / "README.md").read_text("utf-8")
    [row] = re.findall(r"^\| (Do you sell .*) \|$", readme, re.MULTILINE)
    asked, _, before, after = row.split(" | ")
    case = TestCase(id="q12", input=asked)
    assert before == f"{answer(case)} ✅"
    monkeypatch.setenv("BOT_CHANGE", "concise")
    assert after == f"{answer(case)} ❌"

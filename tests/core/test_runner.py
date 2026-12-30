"""Tests for the app runner."""

import asyncio
import functools
import hashlib

from judgeleague.core.runner import current_repeat, run_app
from judgeleague.core.types import Attachment, Step, TestCase


def _run(app, jobs, **options):
    samples = []

    async def keep(case, sample):
        samples.append(sample)

    finished = asyncio.run(run_app(app, jobs, keep, **options))
    return finished, samples


def test_repeat_is_visible_to_sync_and_async_apps():
    case = TestCase(id="a", input="q")

    def sync(case):
        return str(current_repeat())

    async def later(case, suffix):
        return f"{current_repeat()}{suffix}"

    for app, wanted in ((sync, ["0", "1"]), (functools.partial(later, suffix="!"), ["0!", "1!"])):
        _, samples = _run(app, [(case, 0), (case, 1)])
        assert sorted(s.output for s in samples) == wanted


def test_stop_starts_no_new_job():
    jobs = [(TestCase(id=str(i), input="q"), 0) for i in range(5)]
    asked = []

    def app(case):
        asked.append(case.id)
        return "x"

    finished, samples = _run(app, jobs, concurrency=1, stop=lambda: len(asked) >= 2)
    assert not finished and asked == ["0", "1"] and len(samples) == 2


def test_an_app_cannot_change_the_case_and_bad_results_are_errors():
    case = TestCase(id="a", input="q", metadata={"k": 1})

    def app(case):
        case.metadata["k"] = 2
        return 5

    _, (sample,) = _run(app, [(case, 0)])
    assert case.metadata == {"k": 1}
    assert sample.error == "TypeError: the app returned int, not a str or dict"


def _image(uri, **fields):
    return {"kind": "image", "uri": str(uri), "mime": "image/png", **fields}


def test_local_attachments_get_the_digest_of_what_the_app_left(tmp_path):
    path = tmp_path / "out.png"
    shared = Attachment(**_image(path))

    def app(case):
        path.write_bytes(case.id.encode())
        step = Step(kind="action", attachments=[shared])
        return {"output": "x", "attachments": [shared, _image(path)], "steps": [step]}

    jobs = [(TestCase(id=i, input="q"), 0) for i in ("a", "b")]
    _, samples = _run(app, jobs, concurrency=1)
    for sample in samples:
        files = [*sample.attachments, *sample.steps[0].attachments]
        wanted = hashlib.sha256(sample.test_case_id.encode()).hexdigest()
        assert [f.sha256 for f in files] == [wanted] * 3
    assert shared.sha256 is None  # the app's own object is left alone


def test_declared_digest_remote_and_unreadable_files_are_left_alone(tmp_path):
    (tmp_path / "out.png").write_bytes(b"new")
    given = [
        _image(tmp_path / "out.png", sha256="0" * 64),
        _image(tmp_path / "missing.png"),
        _image(tmp_path),  # a folder
        _image("bad\0name.png"),
        _image("https://example.com/a.png"),
    ]

    def app(case):
        return {"output": "x", "attachments": given}

    _, (sample,) = _run(app, [(TestCase(id="a", input="q"), 0)])
    assert sample.error is None
    assert [f.sha256 for f in sample.attachments] == ["0" * 64, None, None, None, None]

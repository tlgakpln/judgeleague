"""Tests for the app runner."""

import asyncio
import functools

from judgeleague.core.runner import current_repeat, run_app
from judgeleague.core.types import TestCase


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

"""Tests for evaluate(), evaluate_grid() and estimate()."""

import _thread
import asyncio
import base64
import json
import threading
import warnings
from pathlib import Path

import httpx
import pytest

import judgeleague
from judgeleague import (
    ExactMatch,
    OpenAICompatible,
    ProviderError,
    Rubric,
    Store,
    TestCase,
    aevaluate,
    estimate,
    evaluate,
    evaluate_grid,
    prompt_app,
    rejudge,
)

pytestmark = pytest.mark.usefixtures("in_tmp")


def echo(case):
    return case.id


def test_scores_stores_and_accounts_judge_calls(cases, fake_judge):
    judge, seen = fake_judge(), []
    run = evaluate(
        cases,
        echo,
        [ExactMatch(), Rubric("good", judge)],
        repeats=2,
        name="first",
        on_progress=lambda *args: seen.append(args),
    )
    assert run.complete and run.name == "first"
    assert [s.id for s in run.samples] == [f"c{i}:{r}" for i in range(4) for r in range(2)]
    assert [s.value for s in run.scores] == [1.0] * 16
    assert {s.judge_id for s in run.scores} == {None, "fake:judge-1"}
    assert sorted({repeat for _, repeat, _ in judge.calls}) == [0, 1]
    assert (run.judge_calls, run.judge_cost_usd) == (8, 4.0)
    assert (run.judge_input_tokens, run.judge_output_tokens) == (80, 40)
    assert run.drift_warnings is None
    assert seen[-1] == (8, 8, 4.0) and len(seen) == 8
    store = Store()
    assert store.get_run(run.id) == run
    assert store.list_runs()[0].complete


def test_unknown_judge_price_is_none_not_zero(cases, fake_judge):
    run = evaluate(cases, echo, [Rubric("good", fake_judge(cost=None))])
    assert (run.judge_calls, run.judge_cost_usd) == (4, None)
    assert Store().get_run(run.id).judge_cost_usd is None


def test_sync_app_runs_concurrently_up_to_the_limit(cases):
    lock, together = threading.Lock(), threading.Barrier(2, timeout=5)
    running = [0, 0]  # now, most

    def app(case):
        with lock:
            running[0] += 1
            running[1] = max(running)
        together.wait()
        with lock:
            running[0] -= 1
        return case.id

    run = evaluate(cases, app, [ExactMatch()], concurrency=2, store=None, lock=None)
    assert running == [0, 2]
    assert all(s.error is None for s in run.samples)


def test_app_errors_and_timeouts_become_invalid_without_a_judge_call(cases, fake_judge):
    judge, release = fake_judge(), threading.Event()

    def app(case):
        if case.id == "c0":
            raise RuntimeError("boom")
        if case.id == "c1":
            release.wait(5)  # a hung sync app
        if case.id == "c2":
            return {"output": "x", "contxt": []}
        return case.id

    run = evaluate(cases, app, [Rubric("good", judge)], timeout=0.05)
    release.set()
    errors = [s.error for s in run.samples]
    assert errors[0] == "RuntimeError: boom"
    assert errors[1] == "TimeoutError: the app did not answer within 0.05 s"
    assert "unknown keys from the app: contxt" in errors[2]
    assert errors[3] is None and len(judge.calls) == 1
    assert [s.status for s in run.scores] == ["invalid"] * 3 + ["ok"]


def test_async_app_timeout_and_dict_result(cases):
    async def app(case):
        if case.id == "c0":
            await asyncio.sleep(5)
        return {"output": case.id, "tool_calls": [{"name": "search"}], "cost_usd": 0.1}

    run = evaluate(cases, app, [ExactMatch()], timeout=0.05)
    assert run.samples[0].error.startswith("TimeoutError")
    assert run.samples[1].tool_calls[0].name == "search"
    assert run.samples[1].cost_usd == 0.1


def test_works_inside_a_running_loop(cases):
    async def main():
        run = evaluate(cases, echo, [ExactMatch()])
        with pytest.raises(KeyboardInterrupt), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            evaluate(cases, interrupted, [ExactMatch()], lock=None)
        again = await aevaluate(cases, echo, [ExactMatch()])
        return run, again

    async def interrupted(case):
        raise KeyboardInterrupt

    run, again = asyncio.run(main())
    assert run.complete and again.complete and again.drift_warnings == []


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_judge_that_cannot_work_ends_the_run(cases, fake_judge, status):
    judge = fake_judge(error=ProviderError("fake", "no such model", status))
    asked = []

    def app(case):
        asked.append(case.id)
        return case.id

    with pytest.raises(ProviderError, match="no such model"), pytest.warns(UserWarning):
        evaluate(cases, app, [Rubric("good", judge)], concurrency=1)
    assert asked == ["c0"]
    (summary,) = Store().list_runs()
    assert not summary.complete and summary.n_samples == 0


def test_another_judge_error_is_an_invalid_score(cases, fake_judge):
    judge = fake_judge(error=ProviderError("fake", "overloaded", 500))
    run = evaluate(cases, echo, [Rubric("good", judge)])
    assert [s.status for s in run.scores] == ["invalid"] * 4


def test_preflight_fails_before_the_first_app_call(cases, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def app(case):
        raise AssertionError("must not be called")

    with pytest.raises(ProviderError, match="missing API key"):
        evaluate(cases, app, [Rubric("good", "openai:gpt-x")])
    with pytest.raises(ValueError, match="no test cases"):
        evaluate([], app, [ExactMatch()])
    with pytest.raises(ValueError, match="unique"):
        evaluate(cases, app, [ExactMatch(), ExactMatch()])
    with pytest.raises(ValueError, match="at least one metric"):
        evaluate(cases, app, [])
    assert Store().list_runs() == []


def test_estimate_calls_nothing(cases):
    metrics = [
        ExactMatch(),
        Rubric("good", "openai:gpt-x"),
        judgeleague.Correctness("openai:gpt-x"),
    ]
    cases[0] = cases[0].model_copy(update={"expected": None})
    assert estimate(cases, metrics, repeats=3) == {"app_calls": 12, "judge_calls": 21}


def test_grid_shares_one_lock_without_false_drift(cases, fake_judge, in_tmp):
    class Model(fake_judge):
        async def complete(self, messages, *, repeat=0, **params):
            completion = await super().complete(messages, repeat=repeat, **params)
            return completion.model_copy(update={"text": messages[-1].content, "cost_usd": 0.0})

    judge, seen = fake_judge(), []
    apps = {name: prompt_app(Model(name), name + ": {input}") for name in ("short", "long")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = evaluate_grid(
            cases, apps, [Rubric("good", judge)], on_progress=lambda *a: seen.append(a)
        )
        second = evaluate_grid(cases, apps, [Rubric("good", judge)])
    assert list(first) == ["short", "long"]
    assert [run.name for run in first.values()] == ["short", "long"]
    assert first["long"].samples[0].output == "long: question 0"
    assert [run.drift_warnings for run in first.values()] == [None, None]
    assert [run.drift_warnings for run in second.values()] == [[], []]
    assert seen[-1] == (8, 8, 4.0)
    assert len(list(in_tmp.glob("eval.lock"))) == 1
    assert all(summary.complete for summary in Store().list_runs())


def test_grid_cost_limit_covers_all_variants(cases, fake_judge):
    apps = {"a": echo, "b": echo}
    with pytest.raises(judgeleague.BudgetExceededError) as caught:
        evaluate_grid(cases, apps, [Rubric("good", fake_judge())], max_cost_usd=2.5, concurrency=1)
    assert caught.value.run.name == "b" and len(caught.value.run.samples) == 1
    assert caught.value.spent == 2.5


def test_interrupting_a_notebook_like_call_cancels_the_run_and_keeps_what_is_done(cases):
    async def app(case):
        if case.id == "c2":
            _thread.interrupt_main()  # as stopping a cell does, while evaluate() waits
            await asyncio.sleep(5)
        return case.id

    async def cell():
        with pytest.raises(KeyboardInterrupt), pytest.warns(UserWarning, match="resume="):
            evaluate(cases, app, [ExactMatch()], concurrency=1)

    loop = asyncio.new_event_loop()  # unlike asyncio.run(), leaves SIGINT alone
    try:
        loop.run_until_complete(cell())
    finally:
        loop.close()
    (summary,) = Store().list_runs()
    assert (summary.complete, summary.n_samples) == (False, 2)


def test_cancellation_passes_through(cases, fake_judge):
    async def main():
        reached = asyncio.Event()

        async def app(case):
            if case.id == "c1":
                reached.set()
                await asyncio.sleep(5)
            return case.id

        judge = fake_judge()
        task = asyncio.create_task(aevaluate(cases, app, [Rubric("good", judge)], concurrency=1))
        await reached.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError), pytest.warns(UserWarning, match="resume="):
            await task

    asyncio.run(main())
    (summary,) = Store().list_runs()
    assert (summary.complete, summary.n_samples) == (False, 1)
    assert Store().get_run(summary.id).judge_cost_usd == 0.5


def test_a_reused_file_name_is_never_judged_with_another_cases_content(cases):
    def draw(case):
        Path("out.png").write_bytes(f"image of {case.id}".encode())
        image = {"kind": "image", "uri": "out.png", "mime": "image/png"}
        return {"output": case.id, "attachments": [image]}

    seen = []

    def judge(request):
        parts = json.loads(request.content)["messages"][-1]["content"]
        url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
        seen.append(base64.b64decode(url.partition(",")[2]))
        message = {"content": json.dumps({"reasoning": "because", "verdict": "pass"})}
        reply = {"choices": [{"message": message, "finish_reason": "stop"}], "model": "judge-1"}
        return httpx.Response(200, json=reply)

    client = httpx.AsyncClient(transport=httpx.MockTransport(judge))
    provider = OpenAICompatible("judge-1", api_key="test", client=client)
    # Judging comes after every app call, so only the last case's image is still there.
    with pytest.warns(UserWarning, match="name the same file"):
        drawn = evaluate(cases, draw, [ExactMatch()], concurrency=1)
        run = rejudge(drawn, [Rubric("good", provider)])
    scores = {s.sample_id: s for s in run.scores}
    for case in cases[:-1]:
        score = scores[f"{case.id}:0"]
        assert score.status == "invalid" and "out.png changed since it was recorded" in score.reason
    assert scores[f"{cases[-1].id}:0"].value == 1
    assert seen == [f"image of {cases[-1].id}".encode()]


def _returns(name):
    """An app that writes and returns the file name(case) gives."""

    def app(case):
        path = Path(name(case))
        path.write_bytes(case.id.encode())
        step = {"kind": "action", "attachments": [_png(path)]}  # one file named twice
        return {"output": case.id, "attachments": [_png(path)], "steps": [step]}

    return app


def _png(path):
    return {"kind": "image", "uri": str(path), "mime": "image/png"}


def _file_notices(cases, app, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        evaluate(cases, app, [ExactMatch()], lock=None, **options)
    return [str(w.message) for w in caught if "name the same file" in str(w.message)]


def test_one_output_path_for_several_cases_or_repeats_warns_once(cases):
    (notice,) = _file_notices(cases, _returns(lambda case: "out.png"))
    assert "4 outputs of 4 case(s) name the same file out.png." in notice
    (notice,) = _file_notices(cases[:1], _returns(lambda case: "out.png"), repeats=2)
    assert "2 outputs of 1 case(s)" in notice


def test_own_file_names_and_echoed_inputs_do_not_warn(cases):
    assert not _file_notices(cases, _returns(lambda case: f"{case.id}.png"))
    Path("in.png").write_bytes(b"input")
    given = [TestCase(id=c.id, input="q", attachments=[_png("in.png")]) for c in cases]

    def echo_input(case):
        return {"output": case.id, "attachments": case.attachments}

    assert not _file_notices(given, echo_input)

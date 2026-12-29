"""Tests for the agent metrics: tool calls, steps, goal and conversation."""

import asyncio
import json

import pytest

from judgeleague.core.types import Sample, Step, TestCase, ToolCall
from judgeleague.metrics import (
    KnowledgeRetention,
    StepEfficiency,
    StepRelevance,
    TaskCompletion,
    ToolCorrectness,
    create_metric,
)
from judgeleague.pipeline import estimate


def _call(name, **arguments):
    return ToolCall(name=name, arguments=arguments)


def _score(expected, actual, **options):
    case = TestCase(id="c", input="q", expected_tools=expected)
    steps = None if actual is None else [Step.from_tool_call(call) for call in actual]
    sample = Sample(test_case_id="c", steps=steps)
    return asyncio.run(ToolCorrectness(**options).score(case, sample))


A, B, C = _call("a", x=1), _call("b"), _call("c")


@pytest.mark.parametrize(
    ("expected", "actual", "options", "value"),
    [
        ([A, B], [B, A], {}, 1),
        ([A, B], [B, A], {"ordered": True}, 0.5),
        ([A, B], [A, B], {"ordered": True}, 1),
        ([A, B, C], [C, A, B], {"ordered": True}, 2 / 3),
        ([A, B], [A], {}, 0.5),
        ([A], [A, B], {}, 0.5),
        ([A], [A, B], {"allow_extra": True}, 1),
        ([A], [A, A], {}, 0.5),
        ([A, A], [A], {}, 0.5),
        ([A], [_call("a", x=2)], {}, 0),
        ([A], [_call("a", x=2)], {"check_arguments": False}, 1),
        ([A], [_call("a", x=True)], {}, 0),
        ([A], [_call("a", x=1.0)], {}, 1),
        ([A], [_call("z")], {}, 0),
        ([A], [], {}, 0),
        ([], [], {}, 1),
        ([], [A], {}, 0),
        ([], [A], {"allow_extra": True}, 0),
    ],
)
def test_value(expected, actual, options, value):
    result = _score(expected, actual, **options)
    assert result.status == "ok"
    assert result.value == pytest.approx(value)
    assert (result.reason is None) == (value == 1)


def test_reason_names_missing_wrong_and_extra_calls():
    result = _score([A, B, C], [_call("a", x=2), C, _call("d", ad="Işık")])
    assert result.reason == (
        'missing: b({}); wrong arguments: a({"x": 2}) instead of a({"x": 1}); '
        'extra: d({"ad": "Işık"})'
    )
    assert result.value == 0.25
    assert _score([A, B], [B, A], ordered=True).reason.startswith("out of order: ")


def test_not_recorded_or_not_expected_is_invalid():
    assert "not recorded" in _score([A], None).reason
    assert "no expected_tools" in _score(None, [A]).reason
    assert _score(None, [A]).status == "invalid"


def test_describe():
    metric = create_metric("tool_correctness", ordered=True)
    assert metric.judge_id is None
    assert create_metric(**metric.describe()).describe() == metric.describe()


def _complete(metric, steps, output="I sent the email."):
    case = TestCase(id="c", input="Send the email", expected="REFERENCE")
    return asyncio.run(metric.score(case, Sample(test_case_id="c", output=output, steps=steps)))


def _verdict(verdict="pass"):
    return json.dumps({"reasoning": "because", "verdict": verdict})


def test_task_completion_shows_the_steps_when_recorded(judge):
    fake = judge(_verdict("fail"))
    step = Step(kind="tool", name="send_email", content={"result": "error: bounced"})
    result = _complete(TaskCompletion(fake), [step])
    assert (result.value, result.reason) == (0, "because")
    system, user = fake.calls[0][0]
    assert "steps contradict does not count" in system.content
    assert 'name="steps"' in user.content and "bounced" in user.content
    assert "REFERENCE" not in user.content


def test_task_completion_with_no_step_at_all_still_shows_that(judge):
    fake = judge(_verdict())
    _complete(TaskCompletion(fake), [])
    assert "(no steps)" in fake.calls[0][0][1].content


def test_task_completion_without_recorded_steps_says_so(judge):
    fake = judge(_verdict())
    result = _complete(TaskCompletion(fake), None)
    assert result.value == 1
    assert result.reason == "steps not recorded, judged from the output alone: because"
    system, user = fake.calls[0][0]
    assert "were not recorded" in system.content and 'name="steps"' not in user.content


def test_task_completion_can_require_steps(judge):
    fake = judge()
    result = _complete(TaskCompletion(fake, require_steps=True), None)
    assert (result.status, fake.calls) == ("invalid", [])
    assert "require_steps" in result.reason


@pytest.mark.parametrize("lang", ["en"])
@pytest.mark.parametrize("scale", ["binary", "1-5"])
def test_task_completion_prompts_and_round_trip(judge, lang, scale):
    fake = judge("x")
    _complete(TaskCompletion(fake, lang=lang, scale=scale), [])
    system = fake.calls[1][0][0].content
    assert "$" not in system and ("- 5:" in system) == (scale == "1-5")
    metric = create_metric("task_completion", provider="ollama:x", lang=lang, scale=scale)
    assert create_metric(**metric.describe()).describe() == metric.describe()


def test_task_completion_refuses_an_unknown_scale():
    with pytest.raises(ValueError, match="scale"):
        create_metric("task_completion", provider="ollama:x", scale="1-10")


def _run(metric, steps=None, case_input="Send the email", output="Done."):
    case = TestCase(id="c", input=case_input, expected="REFERENCE")
    sample = Sample(test_case_id="c", output=output, steps=steps)
    return asyncio.run(metric.score(case, sample))


def _steps(*calls):
    return [Step.from_tool_call(call) for call in calls]


@pytest.mark.parametrize(
    ("calls", "options", "value"),
    [
        ([], {}, 1),
        ([A, B, C], {}, 1),
        ([A, A], {}, 0.5),
        ([A, B, A, A], {}, 0.5),
        ([A, _call("a", x=2)], {}, 1),
        ([A, _call("a", x=True)], {}, 1),
        ([A, _call("a", x=1.0)], {}, 0.5),
        ([B, B, A, A], {"ignore": ["b"]}, 0.75),
        ([B, B, B], {"ignore": ["b"]}, 1),
    ],
)
def test_step_efficiency(calls, options, value):
    result = _run(StepEfficiency(**options), _steps(*calls))
    assert (result.status, result.value) == ("ok", value)
    assert (result.reason is None) == (value == 1)


def test_step_efficiency_ignores_results_and_other_steps():
    again = ToolCall(name="a", arguments={"x": 1}, result="another")
    message = Step(kind="message", content="Looking.")
    result = _run(StepEfficiency(), [message, *_steps(A), message, *_steps(again)])
    assert (result.value, result.reason) == (0.5, 'repeated: a({"x": 1})')


def test_step_efficiency_needs_recorded_steps_and_a_list_of_names():
    result = _run(StepEfficiency())
    assert result.status == "invalid" and "not recorded" in result.reason
    with pytest.raises(ValueError, match="list of tool names"):
        StepEfficiency(ignore="poll")
    metric = create_metric("step_efficiency", ignore=["poll"])
    assert metric.judge_id is None
    assert create_metric(**metric.describe()).describe() == metric.describe()


def _marks(*useful, start=1):
    steps = [{"index": i, "useful": u} for i, u in enumerate(useful, start)]
    return json.dumps({"reasoning": "because", "steps": steps})


def test_step_relevance_numbers_the_steps_and_counts_the_useful_ones(judge):
    fake = judge(_marks(True, False, True))
    result = _run(StepRelevance(fake), _steps(A, B, C), output="OUTPUT")
    assert result.value == pytest.approx(2 / 3)
    assert result.reason == "2 of 3 steps are useful; not useful: 2; because"
    system, user = fake.calls[0][0]
    assert '"steps": [{"index"' in system.content and "$" not in system.content
    assert all(f'name="step {n}"' in user.content for n in (1, 2, 3))
    assert "OUTPUT" not in user.content and "REFERENCE" not in user.content


@pytest.mark.parametrize(
    "reply",
    [
        _marks(True),  # an index is missing
        _marks(True, True, True),
        _marks(True, True, start=0),
        _marks(True, "yes"),
        json.dumps({"reasoning": "r", "steps": [{"index": 1, "useful": True}] * 2}),
        json.dumps({"reasoning": "r", "contexts": []}),
    ],
)
def test_step_relevance_refuses_a_bad_reply(judge, reply):
    fake = judge(reply)
    result = _run(StepRelevance(fake), _steps(A, B))
    assert result.status == "invalid" and '"steps"' in result.reason
    assert len(fake.calls) == 2  # one repair


@pytest.mark.parametrize("steps", [None, []])
def test_step_relevance_needs_steps(judge, steps):
    fake = judge()
    assert _run(StepRelevance(fake), steps).status == "invalid"
    assert fake.calls == []


def _talk(*roles):
    return [{"role": role, "content": f"{role} says {i}"} for i, role in enumerate(roles)]


@pytest.mark.parametrize(("verdict", "value"), [("pass", 1), ("fail", 0)])
def test_knowledge_retention(judge, verdict, value):
    fake = judge(_verdict(verdict))
    talk = _talk("user", "assistant", "user")
    result = _run(KnowledgeRetention(fake), case_input=talk)
    assert (result.value, result.reason) == (value, "because")
    system, user = fake.calls[0][0]
    assert "respects what the user said earlier" in system.content and "$" not in system.content
    assert 'name="input message 1 (user)"' in user.content and "user says 2" in user.content
    assert "REFERENCE" not in user.content


@pytest.mark.parametrize("case_input", ["Hi", _talk("user"), _talk("system", "user", "assistant")])
def test_knowledge_retention_needs_a_conversation(judge, case_input):
    fake = judge()
    metric = KnowledgeRetention(fake)
    result = _run(metric, case_input=case_input)
    assert result.status == "invalid" and "two user messages" in result.reason
    assert fake.calls == []
    assert estimate([TestCase(id="c", input=case_input)], [metric])["judge_calls"] == 0

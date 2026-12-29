"""Tests for prompt_app()."""

import asyncio

import pytest

from judgeleague import Attachment, ExactMatch, Message, TestCase, evaluate, prompt_app
from judgeleague.apps import _messages


class Model:
    model = "m"
    id = "fake:m"

    def __init__(self):
        self.calls = []

    async def complete(self, messages, *, repeat=0, **params):
        from judgeleague.core.types import Completion

        self.calls.append((list(messages), repeat, params))
        return Completion(text="ok", model="m-1", stop_reason="stop", cost_usd=0.1, latency_ms=1)

    async def aclose(self):
        pass


def _ask(app, case):
    return asyncio.run(app(case))


def test_fills_the_template_without_touching_other_braces():
    model = Model()
    app = prompt_app(model, 'Q: {input} C: {contexts} {"a": {b}}', system="S {input}", top=1)
    case = TestCase(id="1", input="what is {contexts}?", contexts=["x {input}", "y"])
    result = _ask(app, case)
    assert result == {"output": "ok", "cost_usd": 0.1, "metadata": {"model": "m-1"}}
    system, user = model.calls[0][0]
    assert system.content == "S what is {contexts}?"
    assert user.content == 'Q: what is {contexts}? C: x {input}\n\ny {"a": {b}}'
    assert model.calls[0][2] == {"top": 1}


def test_chat_input_keeps_the_history():
    model = Model()
    history = [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    case = TestCase(id="1", input=[*history, Message(role="user", content="and?")])
    _ask(prompt_app(model, "[{input}]", system="be short"), case)
    sent = model.calls[0][0]
    assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[-1].content == "[and?]"


def test_the_model_sees_the_files_of_the_case(tmp_path):
    (tmp_path / "p.png").write_bytes(b"x")
    picture = Attachment.from_path(tmp_path / "p.png")
    case = TestCase(id="1", input="What is it?", attachments=[picture])
    [message] = _messages(case, "{input}", None)
    assert [part.type for part in message.content] == ["text", "image"]
    video = Attachment(kind="video", uri="v.mp4", mime="video/mp4")
    with pytest.raises(ValueError, match="not video"):
        _messages(TestCase(id="1", input="q", attachments=[video]), "{input}", None)


def test_mistakes_are_named():
    with pytest.raises(ValueError, match="must contain"):
        prompt_app(Model(), "no field")
    with pytest.raises(ValueError, match="has none"):
        _ask(prompt_app(Model(), "{input} {contexts}"), TestCase(id="1", input="q"))


def test_every_repeat_reaches_the_provider_as_its_own(in_tmp):
    model = Model()
    cases = [TestCase(id="1", input="q", expected="ok")]
    app = prompt_app(model, "{input}")
    run = evaluate(cases, app, [ExactMatch()], repeats=3, max_cost_usd=1)
    assert sorted(repeat for _, repeat, _ in model.calls) == [0, 1, 2]
    assert [s.cost_usd for s in run.samples] == [0.1] * 3

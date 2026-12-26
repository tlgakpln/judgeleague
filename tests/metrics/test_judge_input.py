"""Tests for the blocks a judge sees."""

import asyncio

import pytest

from judgeleague.core.types import Attachment, Message, Sample, Step, TestCase, TextPart, ToolCall
from judgeleague.metrics import Rubric
from judgeleague.metrics.judge_input import case_blocks


def _run(judge, case, sample, **options):
    fake = judge()
    result = asyncio.run(Rubric("be right", fake, **options).score(case, sample))
    return result, fake.calls


def test_chat_input_and_steps_are_shown(judge):
    case = TestCase(id="c", input=[Message(role="user", content="merhaba")])
    steps = [Step.from_tool_call(ToolCall(name="search", arguments={"q": "ışık"}))]
    sample = Sample(test_case_id="c", output="selam", steps=steps)
    result, calls = _run(judge, case, sample, include_steps=True)
    assert result.value == 1
    user = calls[0][0][1].content
    assert 'name="input message 1 (user)">\nmerhaba' in user
    assert '"name": "search"' in user and "ışık" in user
    assert "search" not in calls[0][0][0].content
    assert 'name="steps"' not in _run(judge, case, sample)[1][0][0][1].content


def test_steps_that_were_not_recorded_are_invalid(judge):
    case, sample = TestCase(id="c", input="q"), Sample(test_case_id="c")
    result, calls = _run(judge, case, sample, include_steps=True)
    assert (result.status, calls) == ("invalid", [])
    assert "not recorded" in result.reason
    assert case_blocks(case, Sample(test_case_id="c", steps=[]), steps=True)[-1][1] == "(no steps)"


def test_images_are_sent_as_image_parts(judge, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"not really a png")
    case = TestCase(id="c", input="what is this?", attachments=[Attachment.from_path(path)])
    result, calls = _run(judge, case, Sample(test_case_id="c", output="a cat"))
    assert result.value == 1
    parts = calls[0][0][1].content
    assert [part.type for part in parts].count("image") == 1
    position = next(i for i, part in enumerate(parts) if part.type == "image")
    assert isinstance(parts[position - 1], TextPart)
    assert 'name="input attachment"' in parts[position - 1].text


@pytest.mark.parametrize("kind", ["video", "document", "data"])
def test_other_attachments_are_invalid_not_ignored(judge, kind):
    attachment = Attachment(kind=kind, uri="x.bin", mime="application/octet-stream")
    sample = Sample(test_case_id="c", output="ok", attachments=[attachment])
    result, calls = _run(judge, TestCase(id="c", input="q"), sample)
    assert (result.status, calls) == ("invalid", [])
    assert kind in result.reason


def test_audio_the_provider_cannot_take_is_invalid(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from judgeleague.providers.anthropic import Anthropic

    path = tmp_path / "a.wav"
    path.write_bytes(b"sound")
    case = TestCase(id="c", input="q", attachments=[Attachment.from_path(path)])
    metric = Rubric("be right", Anthropic("m", api_key="test"))
    result = asyncio.run(metric.score(case, Sample(test_case_id="c", output="ok")))
    assert result.status == "invalid"
    assert "does not accept audio" in result.reason

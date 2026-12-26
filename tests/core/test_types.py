"""Tests for the core data models."""

import hashlib
import math
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from judgeleague.core.types import (
    Attachment,
    ImagePart,
    Message,
    MetricResult,
    Run,
    Sample,
    Score,
    Step,
    TestCase,
    ToolCall,
    TrustReport,
)


def test_attachment_from_path(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"not really a png")
    attachment = Attachment.from_path(path)
    assert (attachment.kind, attachment.mime) == ("image", "image/png")
    assert attachment.sha256 == hashlib.sha256(b"not really a png").hexdigest()
    unknown = tmp_path / "data.zzz"
    unknown.write_bytes(b"")
    assert Attachment.from_path(unknown).kind == "document"


def test_message_parts_are_discriminated_and_kind_checked():
    image = {"kind": "image", "uri": "a.png", "mime": "image/png"}
    message = Message(role="user", content=[{"type": "image", "attachment": image}])
    assert isinstance(message.content[0], ImagePart)
    with pytest.raises(ValidationError, match="kind 'audio'"):
        Message(role="user", content=[{"type": "audio", "attachment": image}])


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        TestCase(id="a", input="x", expcted="typo")


def test_sample_id_default():
    assert Sample(test_case_id="a", run_idx=2).id == "a:2"
    assert Sample(id="mine", test_case_id="a").id == "mine"


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1, 1.1, None])
def test_ok_result_needs_finite_value_in_range(value):
    with pytest.raises(ValidationError):
        MetricResult(value=value)


@pytest.mark.parametrize("value", [0.0, 0.5, math.nan])
def test_invalid_result_carries_no_value(value):
    with pytest.raises(ValidationError):
        Score(value=value, status="invalid", sample_id="s", metric="m")


def test_results_cannot_be_mutated_into_nan():
    score = Score(value=1, sample_id="s", metric="m")
    with pytest.raises(ValidationError):
        score.value = math.nan
    assert MetricResult(status="invalid", reason="parse failure").value is None


def test_nan_rejected_inside_metadata():
    with pytest.raises(ValidationError):
        TestCase(id="a", input="x", metadata={"v": [math.nan]})


def test_run_references_and_utc():
    sample = Sample(test_case_id="a")
    with pytest.raises(ValidationError, match="unique"):
        Run(id="r", config_hash="c", samples=[sample, sample])
    with pytest.raises(ValidationError, match="unknown sample"):
        Run(id="r", config_hash="c", scores=[Score(value=1, sample_id="x", metric="m")])
    with pytest.raises(ValidationError):
        Run(id="r", config_hash="c", created_at=datetime(2026, 1, 1))
    local = datetime(2026, 1, 1, 3, tzinfo=timezone(timedelta(hours=3)))
    assert Run(id="r", config_hash="c", created_at=local).created_at.hour == 0


def test_tool_calls_are_read_from_tool_steps():
    call = ToolCall(name="search", arguments={"q": "x"}, result=[1])
    steps = [Step(kind="observation", content="door"), Step.from_tool_call(call, t_ms=5)]
    assert Sample(test_case_id="a", steps=steps).tool_calls == [call]
    assert Sample(test_case_id="a").tool_calls is None
    assert Sample(test_case_id="a", steps=[]).tool_calls == []
    with pytest.raises(ValidationError):
        Sample(test_case_id="a", tool_calls=[call])


def test_tool_step_is_validated():
    assert Step(kind="tool", name="t", content={}).content == {"arguments": {}, "result": None}
    for name, content in [
        (None, {}),
        ("t", None),
        ("t", {"args": {}}),
        ("t", {"arguments": 1}),
        ("t", {"name": "other"}),
    ]:
        with pytest.raises(ValidationError):
            Step(kind="tool", name=name, content=content)


def test_video_is_inferred_from_the_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"")
    assert Attachment.from_path(path).kind == "video"
    assert Attachment.from_path(path, kind="data").kind == "data"


def test_empty_lists_are_not_an_input_or_an_answer():
    for fields in ({"input": []}, {"input": "x", "expected": []}):
        with pytest.raises(ValidationError):
            TestCase(id="a", **fields)


def test_lone_surrogates_are_replaced_in_samples():
    bad, good = "a\ud800", "a\ufffd"
    sample = Sample(
        test_case_id=bad,
        output=bad + " \U0001f600 ışık",
        retrieved_contexts=[bad],
        metadata={bad: [{bad: bad}]},
        steps=[Step(kind="tool", name=bad, content={"arguments": {bad: bad}})],
    )
    assert sample.output == good + " \U0001f600 ışık"
    assert sample.metadata == {good: [{good: good}]}
    assert sample.tool_calls[0].arguments == {good: good}
    assert (sample.tool_calls[0].name, sample.id) == (good, f"{good}:0")
    sample.model_dump_json().encode("utf-8")


def test_lone_surrogates_are_replaced_in_cases_and_reasons():
    case = TestCase(id="1", input=[Message(role="user", content="a\ud800")], expected=["b\udc00"])
    assert case.input[0].content == "a\ufffd"
    assert case.expected == ["b\ufffd"]
    assert Score(sample_id="1:0", metric="m", value=1, reason="c\ud800").reason == "c\ufffd"


def test_score_raw_unit_and_repeat():
    score = Score(value=1, raw=0.4, unit="m", sample_id="s", metric="m")
    assert (score.raw, score.unit, score.repeat) == (0.4, "m", 0)
    with pytest.raises(ValidationError, match="unit"):
        MetricResult(value=1, unit="m")
    sample = Sample(test_case_id="a")
    scores = [Score(value=1, sample_id="a:0", metric="m", repeat=r) for r in (0, 1)]
    Run(id="r", config_hash="c", samples=[sample], scores=scores)
    with pytest.raises(ValidationError, match="one score"):
        Run(id="r", config_hash="c", samples=[sample], scores=[scores[0], scores[0]])


def test_run_cases_must_cover_the_samples():
    case = TestCase(id="a", input="x")
    samples = [Sample(test_case_id="b")]
    Run(id="r", config_hash="c", samples=samples)  # imported results carry no cases
    with pytest.raises(ValidationError, match="unknown case"):
        Run(id="r", config_hash="c", cases=[case], samples=samples)
    with pytest.raises(ValidationError, match="case ids"):
        Run(id="r", config_hash="c", cases=[case, case])


def test_trust_report_is_per_metric():
    report = TrustReport(metric="m", verdict="unverified")
    assert (report.n_invalid, report.violation_rate_upper) == (None, None)
    with pytest.raises(ValidationError):
        TrustReport()

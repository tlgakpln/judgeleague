"""speech_accuracy: the judge transcribes, code compares."""

import asyncio
import json

import pytest

from judgeleague import Attachment, Sample, SpeechAccuracy, TestCase, create_metric
from judgeleague.core.types import Completion


class Ears:
    """Hears the given words and keeps the requests."""

    id, model = "fake:ears", "ears"

    def __init__(self, transcript):
        self.transcript, self.seen = transcript, []

    async def complete(self, messages, *, repeat=0, **params):
        self.seen.append(str(messages))
        text = json.dumps({"reasoning": "because", "transcript": self.transcript})
        return Completion(text=text, model="ears", stop_reason="stop", latency_ms=1)

    async def aclose(self):
        pass


def _file(tmp_path, name="a.wav", kind="audio"):
    (tmp_path / name).write_bytes(b"sound")
    return Attachment.from_path(tmp_path / name, kind)


def _score(ears, expected, files, **options):
    case = TestCase(id="c", input="SECRET WISH", expected=expected)
    sample = Sample(test_case_id="c", output="WRITTEN TEXT", attachments=files)
    return asyncio.run(SpeechAccuracy(ears, **options).score(case, sample))


@pytest.mark.parametrize(
    ("expected", "heard", "value"),
    [
        ("Do not drive for four hours.", "do not drive for four hours", 1),
        ("Do not drive for four hours", "Do drive for four hours", 5 / 6),
        ("nine", "nine nine nine", 0),
        (["at nine thirty", "at half past nine"], "At half past nine.", 1),
        ("We are open", "", 0),
    ],
)
def test_value(tmp_path, expected, heard, value):
    result = _score(Ears(heard), expected, [_file(tmp_path)])
    assert result.status == "ok" and result.value == pytest.approx(value)
    assert (heard or "no speech was heard") in result.reason


def test_characters_for_languages_without_spaces(tmp_path):
    result = _score(Ears("営業中"), "営業日", [_file(tmp_path)], unit="character")
    assert result.value == pytest.approx(2 / 3) and result.unit == "CER"


def test_the_judge_gets_the_recording_and_no_text(tmp_path):
    ears = Ears("hello")
    _score(ears, "EXPECTED WORDS", [_file(tmp_path)])
    (request,) = ears.seen
    assert "audio" in request
    for hidden in ("SECRET WISH", "EXPECTED WORDS", "WRITTEN TEXT"):
        assert hidden not in request


def test_no_recording_and_no_expected_words_cost_no_call(tmp_path):
    ears = Ears("hello")
    assert _score(ears, "hello", []).value == 0
    picture = _file(tmp_path, "a.png", "image")
    assert _score(ears, "hello", [picture]).status == "invalid"
    for expected in (None, "...", [" "]):
        assert _score(ears, expected, [_file(tmp_path)]).status == "invalid"
    assert ears.seen == []


def test_figures_in_expected_are_invalid_without_a_call(tmp_path):
    ears = Ears("at nine")
    result = _score(ears, "at 9", [_file(tmp_path)])
    assert result.status == "invalid" and "as they are spoken" in result.reason
    assert ears.seen == []
    assert _score(ears, ["at 9", "at nine"], [_file(tmp_path)]).value == 1
    assert _score(Ears("Play the MP3"), "play the MP3", [_file(tmp_path)]).value == 1


def test_a_bad_reply_is_invalid_and_options_are_checked(tmp_path):
    assert _score(Ears(["hello"]), "hello", [_file(tmp_path)]).status == "invalid"
    with pytest.raises(ValueError, match="unit must be"):
        SpeechAccuracy(Ears(""), unit="letter")


def test_it_can_be_rebuilt_from_its_description():
    metric = create_metric("speech_accuracy", provider=Ears(""), unit="character")
    assert metric.unit == "character" and metric.kind == "speech_accuracy"

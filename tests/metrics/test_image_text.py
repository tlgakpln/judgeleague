"""Tests for image_text: the judge transcribes, code compares."""

import asyncio
import json
import random

import pytest

from judgeleague import Attachment, ImageText, Sample, TestCase, create_metric
from judgeleague.metrics.image_text import _closest
from judgeleague.metrics.similarity import _distance


def _reply(*texts):
    return json.dumps({"reasoning": "copied", "texts": list(texts)})


def _image(tmp_path, name="drawn.png"):
    path = tmp_path / name
    path.write_bytes(b"picture bytes")
    return Attachment.from_path(path)


def _score(metric, expected, attachments, output="", case_input="Draw the shop front."):
    case = TestCase(id="c", input=case_input, expected=expected)
    sample = Sample(test_case_id="c", output=output, attachments=attachments)
    return asyncio.run(metric.score(case, sample))


@pytest.mark.parametrize(
    ("expected", "texts", "value"),
    [
        ("OPEN", ["OPEN"], 1),
        ("OPEN", ["OPNE"], 0.5),
        ("OPEN", ["OPEN", "Main Street"], 1),  # extra text costs nothing
        ("$3.50", ["$350"], 0.8),  # punctuation counts
        ("-5", ["5"], 0.5),
        ("Happy Birthday", ["HAPPY", "BIRTHDAY"], 1),  # one sign split into lines
        ("Happy Birthday", ["Shop", "HAPPY", "BIRTH", "DAY"], 1),
        ('"Joe\'s" - A', ["\u201cJOE\u2019S\u201d \u2014 \uff21"], 1),
        ("AÇIK", ["açık"], 1),
        (["CLOSED", "SHUT"], ["SHUT"], 1),
        ("OPEN", ["something else entirely"], 0),
        ("OPEN", ["OPEN 24h"], 1),  # how the judge splits the text does not matter
        ("OPEN", ["We are", "now OPNE 24h"], 0.5),
    ],
)
def test_value(judge, tmp_path, expected, texts, value):
    result = _score(ImageText(judge(_reply(*texts))), expected, [_image(tmp_path)])
    assert result.status == "ok"
    assert result.value == pytest.approx(value)


def test_reason_names_what_was_read_expected_and_the_extra_text(judge, tmp_path):
    fake = judge(_reply("OPNE", "Main Street"))
    result = _score(ImageText(fake), "OPEN", [_image(tmp_path)])
    assert result.reason == 'read "OPNE", expected "OPEN"; other text: "Main Street"'
    assert (result.raw, result.unit) == (0.5, "CER")
    nothing = _score(ImageText(judge(_reply("xyzw", "qq"))), "OPEN", [_image(tmp_path)])
    assert nothing.reason == 'read "xyzw", "qq", expected "OPEN"'
    long = _score(ImageText(judge(_reply("a" * 900))), "OPEN", [_image(tmp_path)])
    assert len(long.reason) == 500


def test_the_judge_sees_only_the_images(judge, tmp_path):
    fake = judge(_reply("OPEN"))
    case = TestCase(
        id="c",
        input="INPUT-MARK",
        expected="EXPECTED-MARK",
        contexts=["CONTEXT-MARK"],
        attachments=[_image(tmp_path, "given.png")],
    )
    drawn = _image(tmp_path)
    sample = Sample(test_case_id="c", output="OUTPUT-MARK", attachments=[drawn])
    asyncio.run(ImageText(fake).score(case, sample))
    [(messages, _, _)] = fake.calls
    system, content = messages[0].content, messages[1].content
    texts = system + "".join(part.text for part in content if part.type == "text")
    assert "MARK" not in texts
    assert [part.attachment for part in content if part.type == "image"] == [drawn]
    assert "does not apply to this task" in system and '"texts"' in system


def test_no_image_scores_zero_and_other_files_are_invalid_without_a_call(judge, tmp_path):
    fake = judge(_reply("OPEN"))
    empty = _score(ImageText(fake), "OPEN", [], output="I cannot draw that.")
    assert (empty.value, empty.reason) == (0, "the app returned no image")
    recording = Attachment(kind="audio", uri="a.wav", mime="audio/wav")
    other = _score(ImageText(fake), "OPEN", [recording])
    assert other.status == "invalid" and "no image" in other.reason
    for expected in (None, "  ", ["", "\n"]):
        missing = _score(ImageText(fake), expected, [_image(tmp_path)])
        assert missing.status == "invalid" and "expected" in missing.reason
    huge = _score(ImageText(fake), "a" * 2001, [_image(tmp_path)])
    assert huge.status == "invalid" and "2000" in huge.reason
    assert fake.calls == []


def test_no_text_found_scores_zero(judge, tmp_path):
    for texts in ([], ["  "]):
        result = _score(ImageText(judge(_reply(*texts))), "OPEN", [_image(tmp_path)])
        assert result.value == 0 and result.reason.startswith("no text was found")


def test_too_much_text_and_bad_replies_are_invalid(judge, tmp_path):
    assert _score(ImageText(judge(_reply(*["a"] * 50))), "a", [_image(tmp_path)]).value == 1
    for reply in (_reply(*["a"] * 51), _reply("a" * 2001)):
        result = _score(ImageText(judge(reply)), "a", [_image(tmp_path)])
        assert result.status == "invalid" and "more than 50" in result.reason
    fake = judge(json.dumps({"reasoning": "r", "texts": "OPEN"}))
    result = _score(ImageText(fake), "OPEN", [_image(tmp_path)])
    assert result.status == "invalid" and len(fake.calls) == 2  # one repair


def test_registered_and_described(judge):
    metric = create_metric("image_text", provider=judge())
    assert metric.describe()["provider"] == "fake:judge-1"
    assert metric.describe()["prompt_version"] == "1"


def test_the_closest_run_of_words_equals_trying_every_run():
    rng = random.Random(0)
    for _ in range(400):
        words = ["".join(rng.choices("abc", k=rng.randint(1, 4))) for _ in range(rng.randint(0, 6))]
        target = "".join(rng.choices("abc", k=rng.randint(1, 8)))
        runs = [
            _distance("".join(words[a:b]), target)
            for a in range(len(words))
            for b in range(a + 1, len(words) + 1)
        ]
        edits, start, end = _closest(words, target)
        assert edits == min([*runs, len(target)])
        if edits < len(target):
            assert _distance("".join(words[start:end]), target) == edits

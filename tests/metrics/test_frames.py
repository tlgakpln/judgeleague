"""Frames of a video: their time, the judge's view of them, and what stays as it was."""

import asyncio
import json

import pytest

from judgeleague import ExactMatch, ImageFaithfulness, ImageText, Requirements, compare, evaluate
from judgeleague.baseline import load_baseline, save_baseline
from judgeleague.core.types import Attachment, Completion, Sample, Step, TestCase
from judgeleague.metrics.judge_input import JudgeError, _moment, case_blocks, render_blocks


class Eyes:
    """Replies with the same data to every request and keeps the requests."""

    id, model = "fake:eyes", "eyes"

    def __init__(self, **reply):
        self.reply, self.seen = {"reasoning": "because", **reply}, []

    async def complete(self, messages, *, repeat=0, **params):
        self.seen.append(messages)
        return Completion(
            text=json.dumps(self.reply), model="eyes", stop_reason="stop", latency_ms=1
        )

    async def aclose(self):
        pass


def _frame(at, uri=None):
    return Attachment(kind="image", uri=uri or f"f{at}.png", mime="image/png", at=at)


VIDEO = Attachment(kind="video", uri="clip.mp4", mime="video/mp4")
STILL = Attachment(kind="image", uri="a.png", mime="image/png")


def _score(metric, case=None, files=()):
    case = case or TestCase(id="c", input="q", expected="OPEN")
    sample = Sample(test_case_id="c", output="It opens at 0:05.", attachments=list(files))
    return asyncio.run(metric.score(case, sample))


def _labels(messages):
    texts = [p.text for p in messages[1].content if p.type == "text"]
    return [t.split('name="')[1].split('"')[0] for t in texts if 'name="' in t]


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "00:00"), (5, "00:05"), (12.5, "00:12.5"), (59.9996, "01:00"), (600, "10:00")]
    + [(3725.25, "1:02:05.25")],
)
def test_the_time_is_written_out(seconds, text):
    assert _moment(seconds) == text


def test_only_an_image_has_a_time():
    with pytest.raises(ValueError, match="only an image"):
        Attachment(kind="audio", uri="a.wav", mime="audio/wav", at=1)
    with pytest.raises(ValueError, match="greater than or equal"):
        _frame(-1)


def test_an_attachment_without_a_time_is_stored_as_before():
    assert STILL.model_dump() == {
        "kind": "image",
        "uri": "a.png",
        "mime": "image/png",
        "sha256": None,
    }
    assert Attachment.model_validate_json(_frame(1.5).model_dump_json()) == _frame(1.5)
    assert '"at"' not in TestCase(id="c", input="q", attachments=[STILL]).model_dump_json()


def test_the_judge_gets_the_frames_with_their_times_and_not_the_video():
    judge = Eyes(statements=[{"text": "It opens.", "supported": True}])
    files = [VIDEO, _frame(0), _frame(0.5)]
    case = TestCase(id="c", input="When does it open?", attachments=files)
    assert _score(ImageFaithfulness(judge), case).value == 1
    (messages,) = judge.seen
    assert "moments of one video" in messages[0].content
    labels = _labels(messages)
    assert "input attachment, frame at 00:00" in labels
    assert "input attachment, frame at 00:00.5" in labels
    assert "clip.mp4" not in str(messages)


def test_still_images_are_judged_with_the_same_words_as_before():
    judge = Eyes(statements=[{"text": "It opens.", "supported": True}])
    _score(ImageFaithfulness(judge), TestCase(id="c", input="q", attachments=[STILL]))
    assert "moments of one video" not in judge.seen[0][0].content


def test_a_video_without_frames_is_invalid():
    case = TestCase(id="c", input="q", attachments=[VIDEO, STILL])
    result = _score(ImageFaithfulness(Eyes(statements=[])), case)
    assert result.status == "invalid" and "video" in result.reason


def test_frames_of_two_videos_are_refused():
    blocks = [("output file", f) for f in (_frame(0), _frame(1), _frame(0, "other.png"))]
    with pytest.raises(JudgeError, match="only one video"):
        render_blocks(blocks, "end")
    render_blocks([("input", _frame(1)), ("output", _frame(1))], "end")


def test_requirements_take_the_frames_of_a_returned_video():
    judge = Eyes(answers=[{"index": 1, "answer": "yes"}])
    case = TestCase(id="c", input="q", metadata={"questions": ["Is there one ball?"]})
    files = [VIDEO, _frame(0), _frame(1)]
    assert _score(Requirements(judge, "files"), case, files).value == 1
    assert "moments of one video" in judge.seen[0][0].content


def test_a_sign_in_many_frames_is_one_sign():
    judge = Eyes(texts=["Open", "Main St"] * 40)
    result = _score(ImageText(judge), files=[_frame(n) for n in range(40)])
    assert result.value == 1 and result.reason.endswith('other text: "Main St"')
    stills = [Attachment(kind="image", uri=f"{n}.png", mime="image/png") for n in range(40)]
    assert _score(ImageText(judge), files=stills).status == "invalid"  # 80 pieces


@pytest.mark.parametrize("as_file", [False, True])
def test_another_file_under_the_same_case_id_is_reported(tmp_path, as_file):
    def run(content, name):
        (tmp_path / name).write_bytes(content)
        file = Attachment(kind="image", uri=str(tmp_path / name), mime="image/png")
        case = TestCase(id="c", input="q", expected="ok", attachments=[file])
        return evaluate([case], lambda case: "ok", [ExactMatch()], store=None, lock=None)

    before = run(b"one", "a.png")
    if as_file:
        before = load_baseline(save_baseline(before, tmp_path / "b.json"))
    found = [w for w in compare(before, run(b"two", "b.png")).warnings if "attachments" in w]
    assert found == ["same case id but different attachments: c"]
    same = compare(before, run(b"one", "c.png")).warnings
    assert not [w for w in same if "attachments" in w]


def test_a_text_that_comes_back_keeps_its_place():
    result = _score(
        ImageText(Eyes(texts=["SALE", "50%", "SALE"])),
        TestCase(id="c", input="q", expected="SALE 50%"),
        [_frame(0), _frame(1)],
    )
    assert result.value == 1


@pytest.mark.parametrize("as_file", [False, True])
def test_added_and_removed_files_are_reported(tmp_path, as_file):
    (tmp_path / "a.png").write_bytes(b"one")
    file = Attachment.from_path(tmp_path / "a.png")

    def run(files):
        case = TestCase(id="c", input="q", expected="ok", attachments=files)
        return evaluate([case], lambda case: "ok", [ExactMatch()], store=None, lock=None)

    for one, two in ([], [file]), ([file], []), ([file], [file.model_copy(update={"at": 1})]):
        before = run(one)
        if as_file:
            before = load_baseline(save_baseline(before, tmp_path / "b.json"))
        assert any("attachments" in w for w in compare(before, run(two)).warnings)
        assert not any("attachments" in w for w in compare(before, run(one)).warnings)


def test_a_baseline_that_does_not_know_about_files_stays_silent(tmp_path):
    (tmp_path / "a.png").write_bytes(b"one")
    case = TestCase(
        id="c", input="q", expected="ok", attachments=[Attachment.from_path(tmp_path / "a.png")]
    )
    run = evaluate([case], lambda case: "ok", [ExactMatch()], store=None, lock=None)
    path = save_baseline(run, tmp_path / "b.json")
    data = json.loads(path.read_text("utf-8"))
    del data["attachments"], data["cases"][0]["attachments"]
    path.write_text(json.dumps(data), "utf-8")
    assert not any("attachments" in w for w in compare(load_baseline(path), run).warnings)


def test_every_step_may_bring_a_video_of_its_own():
    steps = [Step(kind="action", name="film", attachments=[VIDEO, _frame(0), _frame(1)])] * 2
    sample = Sample(test_case_id="c", output="done", steps=steps)
    blocks = case_blocks(TestCase(id="c", input="q"), sample, steps=True)
    names = [name for name, value in blocks if not isinstance(value, str)]
    assert names == ["step 1 attachment"] * 2 + ["step 2 attachment"] * 2
    render_blocks(blocks, "end")


def test_frames_in_a_message_stand_for_the_video_of_the_case():
    content = [{"type": "image", "attachment": _frame(0).model_dump()}]
    case = TestCase(id="c", input=[{"role": "user", "content": content}], attachments=[VIDEO])
    blocks = case_blocks(case, Sample(test_case_id="c", output="x"))
    assert [v.kind for _, v in blocks if not isinstance(v, str)] == ["image"]


def test_a_name_that_no_file_can_have_does_not_stop_a_comparison():
    file = Attachment(kind="image", uri="a\0b.png", mime="image/png")
    case = TestCase(id="c", input="q", expected="ok", attachments=[file])
    run = evaluate([case], lambda case: "ok", [ExactMatch()], store=None, lock=None)
    assert not any("attachments" in w for w in compare(run, run).warnings)

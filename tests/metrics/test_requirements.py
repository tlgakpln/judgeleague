"""requirements: fixed questions per case, what the judge sees, and the same exam in two runs."""

import asyncio
import json

import pytest

from judgeleague import Contains, Requirements, compare, evaluate
from judgeleague.baseline import load_baseline, save_baseline
from judgeleague.core.types import Attachment, Completion, Sample, TestCase

BALL = [
    {"id": "ball", "q": "Is there a ball?"},
    {"q": "Is the ball red?", "needs": "ball"},
    {"q": "Is there a person?", "expect": "no"},
]


class Judge:
    """Gives the listed answers and keeps the requests."""

    id, model = "fake:eyes", "eyes"

    def __init__(self, *answers):
        self.answers, self.seen = answers, []

    async def complete(self, messages, *, repeat=0, **params):
        self.seen.append(str(messages))
        items = [{"index": n, "answer": a} for n, a in enumerate(self.answers, 1)]
        text = json.dumps({"reasoning": "because", "answers": items})
        return Completion(text=text, model="eyes", stop_reason="stop", latency_ms=1)

    async def aclose(self):
        pass


def _case(questions, **fields):
    metadata = {} if questions is None else {"questions": questions}
    return TestCase(id="c", input="Draw a red ball, SECRET WISH", metadata=metadata, **fields)


def _score(judge, questions, sample=None, source="text"):
    sample = sample or Sample(test_case_id="c", output="an output")
    return asyncio.run(Requirements(judge, source).score(_case(questions), sample))


@pytest.mark.parametrize(
    ("answers", "value"),
    [
        (("yes", "yes", "no"), 1),
        (("yes", "no", "no"), 2 / 3),
        (("yes", "unclear", "no"), 2 / 3),
        (("no", "yes", "no"), 1 / 3),  # a red ball that is not there is no red ball
        (("yes", "yes", "yes"), 2 / 3),
    ],
)
def test_the_value_is_the_share_of_requirements_met(answers, value):
    result = _score(Judge(*answers), BALL)
    assert result.value == pytest.approx(value)


def test_the_reason_names_what_was_missed_and_what_only_follows():
    reason = _score(Judge("no", "yes", "yes"), BALL).reason
    assert "0 of 3" in reason
    assert "Is there a ball? (no, expected yes)" in reason
    assert "Is the ball red? (follows from ball)" in reason
    assert "Is there a person? (yes, expected no)" in reason


def test_the_judge_sees_neither_the_wish_nor_the_wanted_answer(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    files = [Attachment.from_path(tmp_path / "a.png")]
    judge = Judge("yes", "yes", "no")
    sample = Sample(test_case_id="c", output="Here is your RED BALL", attachments=files)
    assert _score(judge, BALL, sample, "files").value == 1
    (request,) = judge.seen
    assert "a.png" in request and "Is there a person?" in request
    for hidden in ("SECRET WISH", "RED BALL", "expect", "needs"):
        assert hidden not in request


def test_nothing_to_look_at_scores_0_without_a_call():
    judge = Judge("no")
    only_defects = [{"q": "Is there a person?", "expect": "no"}]
    result = _score(judge, only_defects, source="files")
    assert (result.value, result.reason) == (0, "the app returned no file")
    empty = Sample(test_case_id="c", output=" ")
    assert _score(judge, only_defects, empty).value == 0
    assert not judge.seen


def test_a_judge_that_sees_nothing_gives_an_invalid_score():
    result = _score(Judge("unclear", "unclear", "unclear"), BALL)
    assert result.status == "invalid" and "could not answer" in result.reason


@pytest.mark.parametrize(
    ("questions", "problem"),
    [
        (None, "has no 'questions'"),
        ([], "has no 'questions'"),
        ("[{", "not valid JSON"),
        ([" "], "is empty"),
        ([{"q": "A?", "expect": "maybe"}], '"expect" must be'),
        ([{"q": "A?", "need": "b"}], "a question is a text or a mapping"),
        ([{"q": "A?", "needs": "b"}, {"q": "B?", "id": "b"}], "an earlier question"),
        ([{"q": "A?", "id": "a"}, {"q": "B?", "id": "a"}], "used once"),
        ([{"q": "A?", "needs": ["b"]}], "an earlier question"),
        (["A?"] * 31, "more than 30"),
    ],
)
def test_bad_questions_are_invalid_and_cost_nothing(questions, problem):
    judge = Judge("yes")
    result = _score(judge, questions)
    assert result.status == "invalid" and problem in result.reason
    assert not judge.seen


def test_a_csv_cell_and_yaml_booleans_are_read():
    cell = json.dumps([{"q": "Is there a person?", "expect": False}, "Is it red?"])
    assert _score(Judge("no", "yes"), cell).value == 1


def test_source_must_be_chosen():
    with pytest.raises(ValueError, match="source must be"):
        Requirements(Judge(), "both")


@pytest.mark.parametrize("as_file", [False, True])
def test_other_questions_under_the_same_id_are_reported(tmp_path, as_file):
    def run(questions):
        metric = Requirements(Judge("yes"), "text")
        return evaluate([_case(questions)], lambda case: "ok", [metric], store=None, lock=None)

    before = run(["Is it red?"])
    if as_file:
        before = load_baseline(save_baseline(before, tmp_path / "b.json"))
    found = [w for w in compare(before, run(["Is it blue?"])).warnings if "questions" in w]
    assert len(found) == 1 and found[0].endswith(": c")
    assert not [w for w in compare(before, run(["Is it red?"])).warnings if "questions" in w]
    plain = run('["Is it red?"]')  # the same exam, written as a cell of a CSV file
    asked = run([{"q": "Is it red?", "expect": "yes"}])
    assert not [w for r in (plain, asked) for w in compare(before, r).warnings if "questions" in w]


def test_a_first_use_of_the_metric_is_no_changed_exam():
    def run(questions, metric):
        return evaluate([_case(questions)], lambda case: "ok", [metric], store=None, lock=None)

    before = run(None, Contains("ok"))
    after = run(["Is it red?"], Requirements(Judge("yes"), "text"))
    assert not [w for w in compare(before, after).warnings if "questions" in w]

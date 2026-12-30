"""requirements: fixed yes/no questions of each test case, answered by a judge."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import register
from judgeleague.metrics.judge import _REASON_LIMIT, JudgeMetric, _reasoned
from judgeleague.metrics.judge_input import Block, JudgeError, visible

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider

QUESTIONS = "questions"  # the dataset column, kept in the metadata of the case
_ANSWERS = ("yes", "no", "unclear")
_KEYS = {"q", "expect", "id", "needs"}
_MAX_QUESTIONS = 30


@dataclass(frozen=True)
class Question:
    """One requirement: the question, the answer that meets it, and what it depends on."""

    text: str
    expect: str = "yes"
    id: str | None = None
    needs: str | None = None  # id of an earlier question that must be met first


def _question(item: object, known: set[str]) -> Question:
    if isinstance(item, str):
        item = {"q": item}
    if not isinstance(item, Mapping) or not {"q"} <= set(item) <= _KEYS:
        raise ValueError(f'a question is a text or a mapping of "q", {_KEYS - {"q"}}: {item!r}')
    text, expect = item["q"], item.get("expect", "yes")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a question is empty")
    if isinstance(expect, bool):  # YAML reads a bare yes or no as true or false
        expect = "yes" if expect else "no"
    if expect not in ("yes", "no"):
        raise ValueError(f'"expect" must be "yes" or "no", not {expect!r}')
    own, needs = item.get("id"), item.get("needs")
    if own is not None and (not isinstance(own, str) or not own or own in known):
        raise ValueError(f'the "id" of a question must be a text used once: {own!r}')
    if needs is not None and not (isinstance(needs, str) and needs in known):
        raise ValueError(f'"needs" must be the id of an earlier question, not {needs!r}')
    return Question(text.strip(), expect, own, needs)


def read_questions(case: TestCase) -> list[Question]:
    """The questions of a case; ValueError says what is wrong with them."""
    given = case.metadata.get(QUESTIONS)
    if isinstance(given, str) and given.strip().startswith("["):  # a cell of a CSV file
        try:
            given = json.loads(given)
        except ValueError as error:
            raise ValueError(f"{QUESTIONS!r} is not valid JSON: {error}") from error
    if not isinstance(given, list) or not given:
        raise ValueError(f"the test case has no {QUESTIONS!r}: give a list of yes/no questions")
    if len(given) > _MAX_QUESTIONS:
        raise ValueError(f"{len(given)} questions; more than {_MAX_QUESTIONS} are not asked")
    found: list[Question] = []
    for item in given:
        found.append(_question(item, {q.id for q in found if q.id}))
    return found


def exam(case: TestCase) -> object:
    """What the case asks, however it was written, so that two runs can be compared."""
    try:
        return [asdict(question) for question in read_questions(case)]
    except ValueError:
        return case.metadata.get(QUESTIONS)


def _answers_of(count: int):
    """A check for {"answers": [{"index", "answer"}]} with each index from 1 to count once."""

    def check(data: dict) -> dict:
        items = data.get("answers")
        if not isinstance(items, list) or not all(
            isinstance(item, dict)
            and type(item.get("index")) is int
            and item.get("answer") in _ANSWERS
            for item in items
        ):
            raise ValueError(
                '"answers" must be a list of {"index": number, "answer": "yes", "no" or "unclear"}'
            )
        answers = {item["index"]: item["answer"] for item in items}
        if len(items) != count or set(answers) != set(range(1, count + 1)):
            raise ValueError(f'"answers" must have each index from 1 to {count} exactly once')
        return _reasoned(data, "answers", [answers[n] for n in range(1, count + 1)])

    return check


@register("requirements")
class Requirements(JudgeMetric):
    """The share of the test case's own yes/no questions that the output answers as expected.

    source says what the judge looks at: "files" (what the app returned as attachments, such as
    a generated image) or "text" (the output text). The judge never sees the input, so it
    cannot take the wish for the result. Questions come from the column "questions".
    """

    prompt_file = "requirements"

    def __init__(
        self,
        provider: "Provider | str",
        source: str,
        name: str | None = None,
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
    ) -> None:
        super().__init__(provider, name, lang, judge_params, prompt_version, prompt_sha256)
        if source not in ("files", "text"):
            raise ValueError(f'source must be "files" or "text", not {source!r}')
        self.source = source

    def blocker(self, case: TestCase) -> str | None:
        """What is wrong with the questions of the case, so that no call is made."""
        try:
            read_questions(case)
        except ValueError as error:
            return str(error)
        return None

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        questions = read_questions(case)
        shown: list[Block]
        if self.source == "text":
            shown = [("output", sample.output)] if sample.output.strip() else []
        else:
            shown = [("output file", file) for file in visible(sample.attachments)]
        # Nothing to look at would meet every "expect: no", so it is not put to the judge.
        if not shown:
            what = "the output is empty" if self.source == "text" else "the app returned no file"
            return MetricResult(value=0, reason=what)
        asked = [(f"question {n}", q.text) for n, q in enumerate(questions, 1)]
        data = await self._judge(
            self._prompt["task"], "items", [*shown, *asked], _answers_of(len(questions)), repeat
        )
        answers = data["answers"]
        if set(answers) == {"unclear"}:
            raise JudgeError(f"the judge could not answer any question: {data['reasoning']}")
        return _result(questions, answers)


def _result(questions: list[Question], answers: list[str]) -> MetricResult:
    met: dict[str, bool] = {}  # by id, for the questions that depend on them
    missed = []
    for question, answer in zip(questions, answers, strict=True):
        ok = answer == question.expect
        why = f"{answer}, expected {question.expect}"
        if question.needs and not met[question.needs]:
            ok, why = False, f"follows from {question.needs}"
        if question.id:
            met[question.id] = ok
        if not ok:
            missed.append(f"{question.text} ({why})")
    found = len(questions) - len(missed)
    reason = f"{found} of {len(questions)} requirements are met"
    if missed:
        reason += f"; not met: {' | '.join(missed)}"
    return MetricResult(value=found / len(questions), reason=reason[:_REASON_LIMIT])

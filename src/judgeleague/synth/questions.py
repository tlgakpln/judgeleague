"""draft_questions(): questions for the requirements metric, written once by a model."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from judgeleague.core.types import TestCase
from judgeleague.metrics.judge import track_judge_calls
from judgeleague.metrics.judge_input import JudgeError, input_blocks
from judgeleague.metrics.requirements import _MAX_QUESTIONS, QUESTIONS, Question, read_questions
from judgeleague.providers.base import ProviderError
from judgeleague.synth.testset import _ask, _check_limit, _with_provider, load_synth_prompt

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider

MAX_QUESTIONS = 6  # asked for per case unless told otherwise


@dataclass
class Draft:
    """All the cases, in order, and what happened to them."""

    cases: list[TestCase] = field(default_factory=list)
    drafted: int = 0
    kept: int = 0  # had questions already
    failed: list[str] = field(default_factory=list)  # ids left without questions
    unasked: int = 0  # not reached: the cost limit or a provider error
    error: str | None = None  # the provider error that stopped the drafting
    unseen: list[str] = field(default_factory=list)  # drafted without their attachments
    cost_usd: float | None = 0.0  # None: a call of unknown price


def has_questions(case: TestCase) -> bool:
    """False: none, so draft them. ValueError: there are some that the metric cannot read."""
    given = case.metadata.get(QUESTIONS)
    blank = isinstance(given, str) and "".join(given.split()) in ("", "[]")
    if given is None or given == [] or blank:
        return False
    try:
        read_questions(case)
    except ValueError as error:
        raise ValueError(
            f"test case {case.id!r} has {QUESTIONS!r} that cannot be read, so fix or empty "
            f"them: {error}"
        ) from error
    return True


def unseen_note(ids: Sequence[str]) -> str:
    return f"attachments are not sent, so check these drafts closely: {', '.join(ids)}"


def _with_questions(case: TestCase, items: list) -> TestCase:
    return case.model_copy(update={"metadata": {**case.metadata, QUESTIONS: items}})


def _item(question: Question) -> dict:
    item = {
        "q": question.text,
        "id": question.id,
        "needs": question.needs,
        "expect": "no" if question.expect == "no" else None,
    }
    return {key: value for key, value in item.items() if value}


def _usable(case: TestCase, max_questions: int):
    """A check for {"questions": [...]} that the metric itself can read."""

    def check(data: dict) -> dict:
        items = data.get("questions")
        if not isinstance(items, list):
            raise ValueError('"questions" must be a list')
        if len(items) > max_questions:
            raise ValueError(f"{len(items)} questions; give at most {max_questions}")
        found = read_questions(_with_questions(case, items))
        absent = {q.id for q in found if q.id and q.expect == "no"}
        if any(q.needs and (q.expect == "no" or q.needs in absent) for q in found):
            raise ValueError('"needs" cannot be on, or point to, a question with "expect": "no"')
        return {"questions": [_item(q) for q in found]}

    return check


async def draft(
    cases: Sequence[TestCase],
    provider: "Provider",
    *,
    lang: str = "en",
    max_questions: int = MAX_QUESTIONS,
    max_cost_usd: float | None = None,
) -> Draft:
    """One call for each case without questions, until the cost limit or a provider error."""
    if not 1 <= max_questions <= _MAX_QUESTIONS:
        raise ValueError(f"max_questions must be from 1 to {_MAX_QUESTIONS}")
    prompt = load_synth_prompt(lang, "questions")
    _check_limit(provider, max_cost_usd)
    present = [has_questions(case) for case in cases]  # all checked before the first call
    result = Draft()
    stopped: ProviderError | None = None
    with track_judge_calls() as calls:
        for case, has in zip(cases, present, strict=True):
            if has:
                result.kept += 1
            elif stopped or (
                max_cost_usd is not None and sum(c.cost_usd or 0 for c in calls) >= max_cost_usd
            ):
                result.unasked += 1
            else:
                try:
                    found = await _ask(
                        provider,
                        prompt,
                        "write",
                        input_blocks(case),
                        _usable(case, max_questions),
                        max=max_questions,
                    )
                except (JudgeError, ValueError):  # ValueError: a file that cannot be sent
                    result.failed.append(case.id)
                except ProviderError as error:
                    stopped, result.error = error, " ".join(str(error).split())
                    result.unasked += 1
                else:
                    if case.attachments:
                        result.unseen.append(case.id)
                    case = _with_questions(case, found["questions"])
                    result.drafted += 1
            result.cases.append(case)
    # The first call failed and no case had questions: a file would be of no use.
    if stopped and not calls and not result.kept:
        raise stopped
    known = [call.cost_usd for call in calls if call.cost_usd is not None]
    result.cost_usd = sum(known) if len(known) == len(calls) else None
    return result


def summary(result: Draft) -> str:
    """One line on which cases have questions and which do not."""
    text = f"drafted questions for {result.drafted} of {len(result.cases)} test case(s)"
    if result.kept:
        text += f"; {result.kept} had questions already"
    if result.failed:
        text += "; left without questions (no usable reply or an unreadable file): "
        text += ", ".join(result.failed)
    if result.error:
        text += f"; stopped by a provider error, {result.unasked} not asked: {result.error}"
    elif result.unasked:
        # A limit needs a price, so the cost is known here.
        text += f"; stopped at the cost limit after ${result.cost_usd or 0:.4f}"
        text += f", {result.unasked} not asked"
    return text


def draft_questions(
    cases: Sequence[TestCase],
    provider: "Provider | str",
    *,
    lang: str = "en",
    max_questions: int = MAX_QUESTIONS,
    max_cost_usd: float | None = None,
) -> list[TestCase]:
    """The cases, each with yes/no "questions" for the requirements metric; read them first.

    Draft once, review, then save_dataset() the result: an evaluation never writes questions,
    so that two versions of an app sit the same exam. A case that has questions is kept as it
    is; questions that the metric cannot read raise ValueError before any call. A case left
    without (no usable reply, the cost limit, a provider error) is reported in a warning. A
    provider error at the very first call is raised if no case had questions. The inputs are
    sent to the provider, attachments of a case are not.
    """
    result = _with_provider(
        provider,
        lambda model: draft(
            cases,
            model,
            lang=lang,
            max_questions=max_questions,
            max_cost_usd=max_cost_usd,
        ),
    )
    notes = [summary(result)] if result.failed or result.unasked else []
    if result.unseen:
        notes.append(unseen_note(result.unseen))
    if notes:
        warnings.warn("; ".join(notes), stacklevel=2)
    return result.cases

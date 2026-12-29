"""RAG and image judge metrics: faithfulness to text or images, context precision and recall,
answer relevance.

A judge gives verdicts on single items and the value is computed here.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT, JudgeMetric, _reasoned
from judgeleague.metrics.judge_input import Block, case_blocks
from judgeleague.metrics.reference import _answers

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider


def _context_blocks(contexts: Sequence[str]) -> list[Block]:
    return [(f"context {number}", text) for number, text in enumerate(contexts, 1)]


def _not_recorded() -> MetricResult:
    return invalid(
        "the sample has no retrieved_contexts: the app must return them "
        "(the test case's contexts are not used)"
    )


def _check_statements(data: dict) -> dict:
    items = data.get("statements")
    if not isinstance(items, list) or not all(
        isinstance(item, dict)
        and isinstance(item.get("text"), str)
        and item["text"].strip()
        and type(item.get("supported")) is bool
        for item in items
    ):
        raise ValueError(
            '"statements" must be a list of {"text": non-empty text, "supported": true or false}'
        )
    return _reasoned(data, "statements", items)


class _StatementMetric(JudgeMetric):
    """value = supported statements / all statements; the judge lists them in one call."""

    def __init__(
        self,
        provider: "Provider | str",
        name: str | None = None,
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
        max_statements: int = 50,
    ) -> None:
        super().__init__(provider, name, lang, judge_params, prompt_version, prompt_sha256)
        if type(max_statements) is not int or max_statements < 1:
            raise ValueError("max_statements must be a whole number of at least 1")
        self.max_statements = max_statements

    async def _supported_share(
        self, blocks: Sequence[Block], source: str, repeat: int
    ) -> MetricResult:
        data = await self._judge(self._prompt["task"], "items", blocks, _check_statements, repeat)
        items = data["statements"]
        if not items:
            return invalid(f"the judge found no statements in {source}: {data['reasoning']}")
        if len(items) > self.max_statements:
            return invalid(
                f"the judge listed {len(items)} statements in {source}, more than "
                f"max_statements={self.max_statements}"
            )
        missing = [item["text"].strip() for item in items if not item["supported"]]
        found = len(items) - len(missing)
        reason = f"{found} of {len(items)} statements of {source} are supported"
        if missing:
            reason += f"; not supported: {' | '.join(missing)}"
        return MetricResult(value=found / len(items), reason=reason[:_REASON_LIMIT])


@register("faithfulness")
class Faithfulness(_StatementMetric):
    """The share of the output's factual statements that the contexts support.

    Reads the sample's retrieved_contexts; only if the app recorded none (None) the test
    case's contexts. Invalid without contexts, and when the output states no fact.
    """

    prompt_file = "faithfulness"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        contexts = sample.retrieved_contexts
        if contexts is None:
            contexts = case.contexts
        if contexts is None:
            return invalid(
                "no contexts: the sample has no retrieved_contexts and the test case no contexts"
            )
        if not contexts:
            field = "retrieved_contexts" if sample.retrieved_contexts == [] else "contexts"
            return invalid(f"no contexts: {field} is empty")
        blocks = [*case_blocks(case, sample, answers=[]), *_context_blocks(contexts)]
        return await self._supported_share(blocks, "the output", repeat)


@register("image_faithfulness")
class ImageFaithfulness(_StatementMetric):
    """The share of the output's factual statements that the input images support.

    Reads the images among the test case's attachments; the judge model must accept images.
    Invalid without an image, and when the output states no fact.
    """

    prompt_file = "image_faithfulness"
    media = "image"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        files = [file for file in case.attachments if file.kind == self.media]
        if not isinstance(case.input, str):
            parts = [p for m in case.input if not isinstance(m.content, str) for p in m.content]
            files += [p.attachment for p in parts if p.type != "text" and p.type == self.media]
        if not files:
            return invalid(f"no {self.media}: the test case has no {self.media} attachment")
        blocks = case_blocks(case, sample, answers=[])
        return await self._supported_share(blocks, "the output", repeat)


@register("audio_faithfulness")
class AudioFaithfulness(ImageFaithfulness):
    """The share of the output's factual statements that the input recordings support.

    Like image_faithfulness, with the audio attachments; the judge model must accept audio.
    """

    prompt_file = "audio_faithfulness"
    media = "audio"


@register("context_recall")
class ContextRecall(_StatementMetric):
    """The share of the reference answer's statements that the retrieved contexts support.

    Reads only the sample's retrieved_contexts; an empty list scores 0 without a call. Of
    several expected answers the first one is used.
    """

    prompt_file = "context_recall"
    needs_expected = True

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        contexts = sample.retrieved_contexts
        if contexts is None:
            return _not_recorded()
        if not contexts:
            return MetricResult(value=0, reason="the app retrieved no context")
        blocks = case_blocks(case, sample, answers=_answers(case)[:1], output=False)
        blocks += _context_blocks(contexts)
        return await self._supported_share(blocks, "the reference answer", repeat)


def _verdicts_of(count: int, key: str = "contexts"):
    """A check for {key: [{"index", "useful"}]} with each index from 1 to count once."""

    def check(data: dict) -> dict:
        items = data.get(key)
        if not isinstance(items, list) or not all(
            isinstance(item, dict)
            and type(item.get("index")) is int
            and type(item.get("useful")) is bool
            for item in items
        ):
            raise ValueError(
                f'"{key}" must be a list of {{"index": number, "useful": true or false}}'
            )
        useful = {item["index"]: item["useful"] for item in items}
        if len(items) != count or set(useful) != set(range(1, count + 1)):
            raise ValueError(f'"{key}" must have each index from 1 to {count} exactly once')
        return _reasoned(data, "useful", [useful[n] for n in range(1, count + 1)])

    return check


def _average_precision(useful: Sequence[bool]) -> float:
    hits, total = 0, 0.0
    for rank, hit in enumerate(useful, 1):
        if hit:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


@register("context_precision")
class ContextPrecision(JudgeMetric):
    """Whether the useful retrieved contexts come first (rank-weighted average precision).

    value = sum of precision@k over the ranks k of useful contexts / number of useful ones,
    and 0 if none is useful. Reads only the sample's retrieved_contexts, in their order.
    """

    prompt_file = "context_precision"
    needs_expected = True

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        contexts = sample.retrieved_contexts
        if contexts is None:
            return _not_recorded()
        if not contexts:
            return invalid("no contexts: retrieved_contexts is empty")
        blocks = [*case_blocks(case, sample, output=False), *_context_blocks(contexts)]
        check = _verdicts_of(len(contexts))
        data = await self._judge(self._prompt["task"], "items", blocks, check, repeat)
        ranks = [str(rank) for rank, hit in enumerate(data["useful"], 1) if hit]
        reason = f"useful ranks: {', '.join(ranks) or 'none'} of {len(contexts)}; "
        return MetricResult(
            value=_average_precision(data["useful"]),
            reason=(reason + data["reasoning"])[:_REASON_LIMIT],
        )


@register("answer_relevance")
class AnswerRelevance(JudgeMetric):
    """A judge rates 1-5 whether the output addresses the question; truth is not judged."""

    prompt_file = "answer_relevance"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        blocks = case_blocks(case, sample, answers=[])
        return await self._rate(self._prompt["task"], "1-5", blocks, repeat)

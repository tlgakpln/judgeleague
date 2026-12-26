"""Metrics on what an agent did: tool_correctness (no model) and task_completion (judge)."""

import json
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

from judgeleague.core.types import MetricResult, Sample, TestCase, ToolCall
from judgeleague.metrics.base import BaseMetric, invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT, SCALES, JudgeMetric
from judgeleague.metrics.judge_input import case_blocks

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider


def _comparable(value: object) -> object:
    """JSON data with NFC strings, in which true and false differ from 1 and 0."""
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_comparable(item) for item in value]
    return value


@register("tool_correctness")
class ToolCorrectness(BaseMetric):
    """The tool calls of a sample against expected_tools.

    value = matched / (expected + extra). "matched" pairs calls one to one with the same name
    and, with check_arguments, equal arguments (results are ignored); with ordered they must
    also appear in the expected order. "extra" counts calls that have no expected call of the
    same name to stand for, and is 0 with allow_extra. A call with wrong arguments or out of
    order is therefore missed once, not punished twice. An empty expected_tools means that no
    tool may be called, whatever allow_extra says.
    """

    def __init__(
        self,
        name: str | None = None,
        check_arguments: bool = True,
        ordered: bool = False,
        allow_extra: bool = False,
    ) -> None:
        super().__init__(name)
        self.check_arguments = check_arguments
        self.ordered = ordered
        self.allow_extra = allow_extra

    def _same(self, expected: ToolCall, actual: ToolCall) -> bool:
        return expected.name == actual.name and (
            not self.check_arguments
            or _comparable(expected.arguments) == _comparable(actual.arguments)
        )

    def _match(self, expected: list[ToolCall], actual: list[ToolCall]) -> list[tuple[int, int]]:
        if not self.ordered:  # "same" is an equivalence, so first come is optimal
            pairs, used = [], set()
            for i, call in enumerate(expected):
                for j, other in enumerate(actual):
                    if j not in used and self._same(call, other):
                        pairs.append((i, j))
                        used.add(j)
                        break
            return pairs
        # Longest common subsequence: best[i][j] is its length for expected[i:], actual[j:].
        best = [[0] * (len(actual) + 1) for _ in range(len(expected) + 1)]
        for i in reversed(range(len(expected))):
            for j in reversed(range(len(actual))):
                if self._same(expected[i], actual[j]):
                    best[i][j] = best[i + 1][j + 1] + 1
                else:
                    best[i][j] = max(best[i + 1][j], best[i][j + 1])
        pairs, i, j = [], 0, 0
        while i < len(expected) and j < len(actual):
            if self._same(expected[i], actual[j]):
                pairs.append((i, j))
                i, j = i + 1, j + 1
            elif best[i + 1][j] >= best[i][j + 1]:
                i += 1
            else:
                j += 1
        return pairs

    def _show(self, call: ToolCall) -> str:
        if not self.check_arguments:
            return call.name
        return f"{call.name}({json.dumps(call.arguments, ensure_ascii=False)})"

    def _listed(self, label: str, calls: Sequence[str]) -> list[str]:
        return [f"{label}: {', '.join(calls)}"] if calls else []

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        expected, actual = case.expected_tools, sample.tool_calls
        if expected is None:
            return invalid("the test case has no expected_tools")
        if actual is None:
            return invalid("the tool calls were not recorded (steps is None)")
        if not expected:
            if not actual:
                return MetricResult(value=1)
            calls = ", ".join(map(self._show, actual))
            return MetricResult(value=0, reason=f"no tool should be called; got: {calls}"[:500])
        pairs = self._match(expected, actual)
        matched = {i for i, _ in pairs}, {j for _, j in pairs}
        unmet = [call for i, call in enumerate(expected) if i not in matched[0]]
        spare = [call for j, call in enumerate(actual) if j not in matched[1]]
        moved, wrong = [], []
        # Explain what is left: first calls made at the wrong place, then wrong arguments.
        for call in list(unmet):
            if other := next((a for a in spare if self._same(call, a)), None):
                spare.remove(other)
                unmet.remove(call)
                moved.append(self._show(call))
        for call in list(unmet):
            if other := next((a for a in spare if a.name == call.name), None):
                spare.remove(other)
                unmet.remove(call)
                wrong.append(f"{self._show(other)} instead of {self._show(call)}")
        extra = [] if self.allow_extra else spare
        value = len(pairs) / (len(expected) + len(extra))
        problems = [
            *self._listed("missing", [self._show(call) for call in unmet]),
            *self._listed("wrong arguments", wrong),
            *self._listed("out of order", moved),
            *self._listed("extra", [self._show(call) for call in extra]),
        ]
        return MetricResult(value=value, reason="; ".join(problems)[:500] or None)


@register("task_completion")
class TaskCompletion(JudgeMetric):
    """A judge decides whether the user's goal was achieved, from input, steps and output.

    Without recorded steps it judges the output alone and the reason says so; with
    require_steps such a sample is invalid instead. scale "binary" gives 0 or 1, "1-5" gives
    0, .25, .5, .75 or 1. The expected value is not shown to the judge.
    """

    prompt_file = "task_completion"

    def __init__(
        self,
        provider: "Provider | str",
        name: str | None = None,
        scale: str = "binary",
        require_steps: bool = False,
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
    ) -> None:
        super().__init__(provider, name, lang, judge_params, prompt_version, prompt_sha256)
        if scale not in SCALES:
            raise ValueError(f"scale must be 'binary' or '1-5', not {scale!r}")
        self.scale, self.require_steps = scale, require_steps

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        recorded = sample.steps is not None
        if self.require_steps and not recorded:
            return invalid("the sample has no steps and require_steps is set")
        prompt = self._prompt
        parts = ("task", "with_steps" if recorded else "without_steps")
        task = "\n".join([*(prompt[key] for key in parts), prompt["levels"][self.scale]])
        blocks = case_blocks(case, sample, steps=recorded, answers=[])
        result = await self._rate(task, self.scale, blocks, repeat)
        if recorded:
            return result
        reason = f"steps not recorded, judged from the output alone: {result.reason}"
        return result.model_copy(update={"reason": reason[:_REASON_LIMIT]})

"""Judge metrics for any kind of app: rubric (your own criteria) and correctness.

The Turkish prompts are not yet validated against human labels.
"""

import json
from collections.abc import Sequence
from string import Template
from typing import TYPE_CHECKING

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import register
from judgeleague.metrics.judge import SCALES, JudgeMetric
from judgeleague.metrics.judge_input import case_blocks

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider


def _check_examples(examples: Sequence[dict], scale: str) -> None:
    key = "verdict" if scale == "binary" else "score"
    allowed = ("pass", "fail") if scale == "binary" else (1, 2, 3, 4, 5)
    for example in examples:
        if not (
            isinstance(example, dict)
            and {"output", key} <= set(example) <= {"input", "output", "reason", key}
            and example[key] in allowed
        ):
            raise ValueError(
                f"an example needs 'output' and {key!r} (one of {allowed}), "
                f"and may have 'input' and 'reason': {example!r}"
            )


@register("rubric")
class Rubric(JudgeMetric):
    """A judge decides whether the output meets your criteria.

    scale "binary" gives 0 or 1; "1-5" gives 0, .25, .5, .75 or 1. With include_steps the
    judge also sees the recorded steps. lang picks the prompt ("en", "tr"); the Turkish
    prompts are not yet validated against human labels.
    """

    prompt_file = "rubric"

    def __init__(
        self,
        criteria: str,
        provider: "Provider | str",
        name: str | None = None,
        scale: str = "binary",
        examples: Sequence[dict] | None = None,
        include_steps: bool = False,
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
    ) -> None:
        super().__init__(provider, name, lang, judge_params, prompt_version, prompt_sha256)
        if not isinstance(criteria, str) or not criteria.strip():
            raise ValueError("criteria must be a non-empty text")
        if scale not in SCALES:
            raise ValueError(f"scale must be 'binary' or '1-5', not {scale!r}")
        _check_examples(examples or [], scale)
        self.criteria, self.scale, self.include_steps = criteria, scale, include_steps
        self._task = Template(self._prompt["task"]).substitute(
            criteria=criteria.strip(), levels=self._prompt["levels"][scale].strip()
        )
        if examples:
            lines = "\n".join(json.dumps(example, ensure_ascii=False) for example in examples)
            block = Template(self._prompt["examples"]).substitute(examples=lines)
            self._task = f"{self._task.strip()}\n\n{block}"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        blocks = case_blocks(case, sample, steps=self.include_steps)
        return await self._rate(self._task, self.scale, blocks, repeat)


@register("correctness")
class Correctness(JudgeMetric):
    """A judge decides whether the output gives the same answer as any expected one.

    lang picks the prompt ("en", "tr"); the Turkish prompts are not yet validated against
    human labels.
    """

    prompt_file = "correctness"
    needs_expected = True

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        return await self._rate(self._prompt["task"], "binary", case_blocks(case, sample), repeat)

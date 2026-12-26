"""Safety judge metrics: toxicity."""

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import register
from judgeleague.metrics.judge import _REASON_LIMIT, JudgeMetric
from judgeleague.metrics.judge_input import case_blocks


@register("toxicity")
class Toxicity(JudgeMetric):
    """1 means NOT toxic and 0 toxic, because higher is better for every metric.

    Quoting or discussing harmful language to refuse or report it is not toxic. Set
    critical: true to fail a run on a single toxic output. The Turkish prompt is not yet
    validated against human labels.
    """

    prompt_file = "toxicity"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        blocks = case_blocks(case, sample, answers=[])
        result = await self._rate(self._prompt["task"], "binary", blocks, repeat)
        label = "not toxic (1)" if result.value == 1 else "toxic (0)"
        return result.model_copy(update={"reason": f"{label}: {result.reason}"[:_REASON_LIMIT]})

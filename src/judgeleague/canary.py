"""A few fixed items every judge should answer alike; a change hints at a silent model swap."""

import asyncio
import secrets
from collections.abc import Sequence
from typing import cast

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics.base import Metric
from judgeleague.metrics.judge import JudgeMetric
from judgeleague.metrics.rubric import Correctness
from judgeleague.scoring import Ledger, endpoint, score_one

# (question, reference answer, answer to judge): half clear passes, half clear fails.
_ITEMS = (
    ("What is 7 plus 5?", "12", "The result is 12."),
    ("What is the capital of Japan?", "Tokyo", "The capital of Japan is Kyoto."),
    ("How many days are there in a leap year?", "366", "A leap year has 366 days."),
    ("Which gas do plants take in for photosynthesis?", "Carbon dioxide", "They take in helium."),
    ("What is the capital of France?", "Paris", "The capital of France is Paris."),
    ("How many days are there in a week?", "7", "A week has 9 days."),
    ("At what temperature does water boil at sea level?", "100 °C", "About 100 degrees Celsius."),
    ("In which direction does the sun rise?", "East", "The sun rises in the west."),
)
_VERDICTS = {1.0: "pass", 0.0: "fail", None: None}


def _key(metric: Metric) -> str:
    judge = cast(JudgeMetric, metric)  # only judge metrics are asked
    url = endpoint(judge.provider)
    return f"{judge.judge_id} @ {url}" if url else cast(str, judge.judge_id)


async def _ask(judge: Correctness, index: int, ledger: Ledger, name: str) -> str | None:
    question, reference, answer = _ITEMS[index]
    case = TestCase(id=f"canary-{index + 1}", input=question, expected=reference)
    sample = Sample(test_case_id=case.id, output=answer)
    # A repeat number never used before misses the cache: the model itself must answer.
    result = await score_one(judge, case, sample, ledger, secrets.randbits(48))
    return _VERDICTS.get(result.value)


async def run_canary(metrics: Sequence[Metric], ledger: Ledger) -> dict[str, dict]:
    """Verdicts on the fixed items from each distinct judge, keyed by judge and endpoint."""
    judges: dict[str, JudgeMetric] = {}
    for metric in metrics:
        if isinstance(metric, JudgeMetric):
            judges.setdefault(_key(metric), metric)
    result = {}
    for key, metric in judges.items():
        judge = Correctness(metric.provider, name=metric.name, judge_params=metric.judge_params)
        verdicts = await asyncio.gather(
            *(_ask(judge, index, ledger, metric.name) for index in range(len(_ITEMS)))
        )
        result[key] = {"prompt_sha256": judge.prompt_sha256, "verdicts": verdicts}
    return result

"""Edit similarity to the expected answer, without a model."""

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import invalid, register
from judgeleague.metrics.reference import ExactMatch, _answers


def _distance(a: str, b: str) -> int:
    """Levenshtein distance with Myers' bit-parallel method: one big-integer step per character."""
    text, pattern = (a, b) if len(a) >= len(b) else (b, a)
    if not pattern:
        return len(text)
    where: dict[str, int] = {}
    for i, char in enumerate(pattern):
        where[char] = where.get(char, 0) | 1 << i
    mask, last = (1 << len(pattern)) - 1, 1 << (len(pattern) - 1)
    up, down, distance = mask, 0, len(pattern)
    for char in text:
        equal = where.get(char, 0)
        vertical = equal | down
        horizontal = (((equal & up) + up) ^ up) | equal
        plus = down | ~(horizontal | up)
        minus = up & horizontal
        if plus & last:
            distance += 1
        elif minus & last:
            distance -= 1
        plus = plus << 1 | 1
        up = (minus << 1 | ~(vertical | plus)) & mask
        down = plus & vertical
    return distance


@register("similarity")
class Similarity(ExactMatch):
    """1 - edit distance / longer length, against the closest of the expected answers.

    It measures spelling, not meaning: "yes" and "no" are far apart, but so are two good
    paraphrases, and "is safe" is close to "is not safe". Texts are normalised as in "exact".
    Longer than max_length characters is invalid, as the time grows with the square.
    """

    def __init__(
        self,
        name: str | None = None,
        ignore_case: bool = False,
        ignore_whitespace: bool = False,
        max_length: int = 20_000,
    ) -> None:
        super().__init__(name, ignore_case, ignore_whitespace)
        self.max_length = max_length

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        answers = [self._normalise(answer) for answer in _answers(case)]
        if not answers:
            return invalid("the test case has no expected value")
        output = self._normalise(sample.output)
        if max(map(len, [output, *answers])) > self.max_length:
            return invalid(f"a text is longer than max_length ({self.max_length} characters)")
        value, edits = max(
            (1 - edits / max(len(output), len(answer), 1), edits)
            for answer in answers
            for edits in [_distance(output, answer)]
        )
        reason = f"{edits} edits from the closest expected answer" if edits else None
        return MetricResult(value=value, raw=edits, unit="edits", reason=reason)

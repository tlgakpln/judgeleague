"""Edit similarity and word accuracy against the expected answer, without a model."""

import re
import unicodedata

import regex

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import BaseMetric, invalid, register
from judgeleague.metrics.reference import ExactMatch, _answers

_MAX_WORDS = 20_000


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


def _word_list(text: str) -> list[str]:
    """Lower-case words without punctuation; an apostrophe inside a word is dropped."""
    text = re.sub(r"(?<=\w)['\u2019](?=\w)", "", unicodedata.normalize("NFKC", text).casefold())
    return regex.findall(r"[\p{L}\p{M}\p{N}]+", text)


@register("word_accuracy")
class WordAccuracy(BaseMetric):
    """1 - word error rate (WER), not below 0: for transcripts of speech.

    WER = (wrong + missing + extra words) / words of the expected transcript, against the
    closest expected answer. Case and punctuation do not count; "nine" and "9" are different
    words, so write the expected transcript the way your system writes numbers.
    """

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        answers = [words for answer in _answers(case) if (words := _word_list(answer))]
        if not answers:
            return invalid("the test case has no expected words")
        output = _word_list(sample.output)
        if max(map(len, [output, *answers])) > _MAX_WORDS:
            return invalid(f"a text is longer than {_MAX_WORDS} words")
        codes: dict[str, str] = {}  # one character per word, so that _distance counts words

        def coded(words: list[str]) -> str:
            return "".join(codes.setdefault(word, chr(len(codes))) for word in words)

        rate, errors = min(
            (errors / len(answer), errors)
            for answer in answers
            for errors in [_distance(coded(output), coded(answer))]
        )
        reason = f"{errors} word error(s), WER {rate:.2f}" if errors else None
        return MetricResult(value=max(0.0, 1 - rate), raw=rate, unit="WER", reason=reason)

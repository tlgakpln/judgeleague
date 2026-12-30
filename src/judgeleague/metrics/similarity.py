"""Edit similarity, word and character accuracy against the expected answer, without a model."""

import re
import unicodedata

import regex

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import BaseMetric, invalid, register
from judgeleague.metrics.reference import ExactMatch, _answers

_MAX_UNITS = 20_000  # words or characters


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


class _ErrorRate(BaseMetric):
    """1 - (wrong + missing + extra units) / units of the closest expected answer, not below 0."""

    _unit: str  # what is counted, in reasons
    _rate: str  # name of the error rate

    def _split(self, text: str) -> list[str]:
        raise NotImplementedError

    def _compare(self, case: TestCase, text: str) -> MetricResult:
        answers = [units for answer in _answers(case) if (units := self._split(answer))]
        if not answers:
            return invalid(f"the test case has no expected {self._unit}s")
        output = self._split(text)
        if max(map(len, [output, *answers])) > _MAX_UNITS:
            return invalid(f"a text is longer than {_MAX_UNITS} {self._unit}s")
        codes: dict[str, str] = {}  # one character per unit, so that _distance counts units

        def coded(units: list[str]) -> str:
            return "".join(codes.setdefault(unit, chr(len(codes))) for unit in units)

        rate, errors = min(
            (errors / len(answer), errors)
            for answer in answers
            for errors in [_distance(coded(output), coded(answer))]
        )
        reason = f"{errors} {self._unit} error(s), {self._rate} {rate:.2f}" if errors else None
        return MetricResult(value=max(0.0, 1 - rate), raw=rate, unit=self._rate, reason=reason)

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        return self._compare(case, sample.output)


@register("word_accuracy")
class WordAccuracy(_ErrorRate):
    """1 - word error rate (WER), not below 0: for transcripts of speech.

    WER = (wrong + missing + extra words) / words of the expected transcript, against the
    closest expected answer. Case and punctuation do not count; "nine" and "9" are different
    words, so write the expected transcript the way your system writes numbers.
    """

    _unit, _rate = "word", "WER"

    def _split(self, text: str) -> list[str]:
        return _word_list(text)


@register("character_accuracy")
class CharacterAccuracy(_ErrorRate):
    """1 - character error rate (CER), not below 0: for text in Japanese, Chinese or Thai.

    CER = (wrong + missing + extra characters) / characters of the expected answer, against the
    closest expected answer. Whitespace is ignored completely, so that spacing differences do
    not count; case and punctuation do not count either, as in "word_accuracy". A character
    is a Unicode code point after NFKC, so a Thai vowel or tone mark counts as one.
    """

    _unit, _rate = "character", "CER"

    def _split(self, text: str) -> list[str]:
        return list("".join(_word_list(text)))

"""Metrics that need no model: exact, contains and regex checks."""

import re
import unicodedata
from collections.abc import Sequence

import regex

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import BaseMetric, invalid, register

_REGEX_TIMEOUT = 1.0  # seconds; some patterns backtrack for ever
_DOTTED_AND_DOTLESS = str.maketrans({"\u0130": "i", "\u0131": "i"})


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _fold(text: str) -> str:
    """Casefold for comparison, treating the four Turkish i's (İ I i ı) as one letter.

    This deliberately makes ı and i equal: without knowing the language, "I" may be the
    capital of either. The dot above is removed only where it follows an i.
    """
    folded = _nfc(_nfc(text).translate(_DOTTED_AND_DOTLESS).casefold())
    return folded.replace("i\u0307", "i")


def _answers(case: TestCase) -> list[str]:
    """The acceptable answers; empty when the case defines none."""
    expected = case.expected
    if expected is None:
        return []
    return [expected] if isinstance(expected, str) else expected


def _verdict(passed: bool, reason: str) -> MetricResult:
    return MetricResult(value=1) if passed else MetricResult(value=0, reason=reason)


@register("exact")
class ExactMatch(BaseMetric):
    """The output equals the expected answer, or any of them."""

    def __init__(
        self, name: str | None = None, ignore_case: bool = False, ignore_whitespace: bool = False
    ) -> None:
        super().__init__(name)
        self.ignore_case = ignore_case
        self.ignore_whitespace = ignore_whitespace

    def _normalise(self, text: str) -> str:
        text = _nfc(text).strip()
        if self.ignore_whitespace:
            text = " ".join(text.split())
        return _fold(text) if self.ignore_case else text

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        answers = _answers(case)
        if not answers:
            return invalid("the test case has no expected value")
        output = self._normalise(sample.output)
        same = any(output == self._normalise(answer) for answer in answers)
        return _verdict(same, "output differs from the expected answer")


@register("contains")
class Contains(BaseMetric):
    """The output contains an expected answer, or all or any of the given texts."""

    def __init__(
        self,
        name: str | None = None,
        texts: Sequence[str] | None = None,
        mode: str = "all",
        ignore_case: bool = False,
    ) -> None:
        super().__init__(name)
        if mode not in ("all", "any"):
            raise ValueError(f"mode must be 'all' or 'any', not {mode!r}")
        if texts is not None:
            if not isinstance(texts, list | tuple) or not texts:
                raise ValueError("texts must be a non-empty list")
            if not all(isinstance(text, str) and text for text in texts):
                raise ValueError("every search text must be a non-empty string")
        self.texts = None if texts is None else list(texts)
        self.mode = mode
        self.ignore_case = ignore_case

    def _normalise(self, text: str) -> str:
        return _fold(text) if self.ignore_case else _nfc(text)

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        texts, mode = self.texts, self.mode
        if texts is None:
            # Several expected answers are alternatives, whatever the mode says.
            texts, mode = [a.strip() for a in _answers(case) if a.strip()], "any"
            if not texts:
                return invalid("the test case has no expected value to search for")
        output = self._normalise(sample.output)
        missing = [text for text in texts if self._normalise(text) not in output]
        passed = not missing if mode == "all" else len(missing) < len(texts)
        return _verdict(passed, f"output does not contain {', '.join(map(repr, missing))}"[:300])


def _plain_braces(pattern: str) -> str:
    # In the regex package a{s} means "a with typos"; in re those braces are literal text.
    tokens = r"\\N\{[^}]*\}|\\.|\{\d*,?\d*\}|\{"
    return re.sub(tokens, lambda m: r"\{" if m[0] == "{" else m[0], pattern, flags=re.DOTALL)


@register("regex")
class RegexMatch(BaseMetric):
    """The output matches a regular expression.

    Patterns use the syntax of Python's re module. ignore_case pairs İ, I, i
    and ı but, unlike the other metrics, compares character by character (a decomposed "i̇" or
    "ß"/"SS" differ). A match that takes over a second is invalid.
    """

    def __init__(
        self,
        pattern: str,
        name: str | None = None,
        full_match: bool = False,
        ignore_case: bool = False,
    ) -> None:
        super().__init__(name)
        try:
            re.compile(pattern)  # rejects what only the regex package understands
            text = self._normalise(_plain_braces(_nfc(pattern)), ignore_case)
            self._regex = regex.compile(text, regex.IGNORECASE if ignore_case else 0)
        except (re.error, regex.error) as error:
            raise ValueError(f"bad pattern {pattern!r}: {error}") from error
        self.pattern = pattern
        self.full_match = full_match
        self.ignore_case = ignore_case

    @staticmethod
    def _normalise(text: str, ignore_case: bool) -> str:
        # Unlike re, the regex package does not pair i with ı.
        return text.translate(_DOTTED_AND_DOTLESS) if ignore_case else text

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        match = self._regex.fullmatch if self.full_match else self._regex.search
        output = self._normalise(_nfc(sample.output), self.ignore_case)
        try:
            found = match(output, timeout=_REGEX_TIMEOUT) is not None
        except TimeoutError:
            return invalid(f"matching took over {_REGEX_TIMEOUT:g} s: {self.pattern!r}")
        return _verdict(found, f"output does not match {self.pattern!r}"[:300])

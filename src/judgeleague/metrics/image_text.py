"""Is the text drawn in a generated image right? The judge transcribes, code compares."""

import asyncio
import unicodedata

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT, JudgeMetric, _reasoned
from judgeleague.metrics.judge_input import is_video
from judgeleague.metrics.reference import _answers, _fold

_MAX_PIECES = 50
_MAX_CHARS = 2_000  # of the transcript and of each expected answer: the time grows with both
# Typographic quotes and dashes to plain ones; other punctuation and symbols stay as they are.
_PLAIN = str.maketrans(
    dict.fromkeys("\u2018\u2019\u201a\u201b\u2032", "'")
    | dict.fromkeys("\u201c\u201d\u201e\u201f\u2033", '"')
    | dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
)


def _normalise(text: str) -> str:
    """NFKC, no case, no whitespace, plain quotes and dashes."""
    return "".join(_fold(unicodedata.normalize("NFKC", text).translate(_PLAIN)).split())


def _expected(case: TestCase) -> list[tuple[str, str]]:
    """(normalised, as written) of every expected answer that holds any text."""
    return [(plain, answer) for answer in _answers(case) if (plain := _normalise(answer))]


def _closest(words: list[str], target: str) -> tuple[int, int, int]:
    """(edits, start, end) of the run of whole words that is nearest to the target.

    One table for all runs: a run may begin before any word and must end after one.
    """
    rows = len(target) + 1
    best = (rows - 1, 0, 0)  # no words at all: every letter is missing
    column = [(i, 0) for i in range(rows)]  # (edits, minus the first word: later is shorter)
    for number, word in enumerate(words):
        column[0] = (0, -number)
        for i in range(1, rows):
            column[i] = min(column[i], (column[i - 1][0] + 1, column[i - 1][1]))
        for letter in word:
            before, column[0] = column[0], (column[0][0] + 1, column[0][1])
            for i in range(1, rows):
                kept = (before[0] + (letter != target[i - 1]), before[1])
                before = column[i]
                column[i] = min(
                    kept, (before[0] + 1, before[1]), (column[i - 1][0] + 1, column[i - 1][1])
                )
        edits, start = column[-1]
        if edits < best[0]:
            best = (edits, -start, number + 1)
    return best


def _joined(words: list[tuple[int, str, str]]) -> list[str]:
    """The words of each piece as one text again."""
    pieces: dict[int, list[str]] = {}
    for number, word, _ in words:
        pieces.setdefault(number, []).append(word)
    return [" ".join(found) for found in pieces.values()]


def _quoted(pieces: list[str]) -> str:
    return ", ".join(f'"{piece}"' for piece in pieces)


def _check_texts(data: dict) -> dict:
    texts = data.get("texts")
    if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
        raise ValueError('"texts" must be a list of strings')
    return _reasoned(data, "texts", texts)


@register("image_text")
class ImageText(JudgeMetric):
    """1 - character error rate of the text drawn in the generated image, not below 0.

    The judge transcribes the text in the images among the output's attachments and is shown
    neither the input nor the expected text; code compares. Every run of whole words is held
    against each expected answer and the closest one counts, so other text in the image costs
    nothing. Punctuation and symbols count; case, whitespace and the shape of quotes and dashes
    do not. The value mixes mistakes of the image with reading mistakes of the judge, and it is
    not validated against human labels.
    """

    prompt_file = "image_text"
    needs_expected = True

    def blocker(self, case: TestCase) -> str | None:
        if reason := super().blocker(case):
            return reason
        return None if _expected(case) else "the test case has no expected text"

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        if not sample.attachments:
            return MetricResult(value=0, reason="the app returned no image")
        images = [("output attachment", f) for f in sample.attachments if f.kind == "image"]
        if not images:
            return invalid("no image: the output has no image attachment")
        answers = _expected(case)
        if max(len(plain) for plain, _ in answers) > _MAX_CHARS:
            return invalid(f"an expected text is longer than {_MAX_CHARS} characters")
        data = await self._judge(self._prompt["task"], "items", images, _check_texts, repeat)
        pieces = [text.strip() for text in data["texts"] if text.strip()]
        many = len(pieces) > _MAX_PIECES or sum(map(len, pieces)) > _MAX_CHARS
        if many and is_video(file for _, file in images):  # one sign in sixty frames is one sign
            first: dict[str, str] = {}
            for piece in pieces:
                first.setdefault(_normalise(piece), piece)
            pieces = list(first.values())
        # A judge may split a sign into pieces or join two signs, so whole words are compared.
        words = [
            (n, word, plain)
            for n, piece in enumerate(pieces)
            for word in piece.split()
            if (plain := _normalise(word))
        ]
        plain_words = [plain for *_, plain in words]
        if len(pieces) > _MAX_PIECES or sum(map(len, plain_words)) > _MAX_CHARS:
            return invalid(
                f"the judge listed more than {_MAX_PIECES} pieces or {_MAX_CHARS} characters"
            )
        wanted = _quoted([answer for _, answer in answers])
        if not words:
            return MetricResult(value=0, reason=_cut(f"no text was found; expected {wanted}"))
        found = []
        for target, written in answers:
            edits, start, end = await asyncio.to_thread(_closest, plain_words, target)
            found.append((edits / len(target), start, end, written))
        rate, start, end, answer = min(found)
        # Where nothing matches at all, no word is "the sign" and the rest "other text".
        if rate >= 1:
            start, end = 0, len(words)
        reason = f'read {_quoted(_joined(words[start:end]))}, expected "{answer}"'
        if other := _joined(words[:start]) + _joined(words[end:]):
            reason += f"; other text: {_quoted(other)}"
        return MetricResult(value=max(0.0, 1 - rate), raw=rate, unit="CER", reason=_cut(reason))


def _cut(reason: str) -> str:
    # A transcript may hold lone surrogates, which cannot be stored as UTF-8.
    return reason.encode("utf-8", "backslashreplace").decode("utf-8")[:_REASON_LIMIT]

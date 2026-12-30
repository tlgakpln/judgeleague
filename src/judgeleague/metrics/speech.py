"""Does a generated recording say the expected words? The judge transcribes, code compares."""

from typing import TYPE_CHECKING

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import invalid, register
from judgeleague.metrics.judge import _REASON_LIMIT, JudgeMetric, _reasoned
from judgeleague.metrics.reference import _answers
from judgeleague.metrics.similarity import CharacterAccuracy, WordAccuracy, _word_list

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider

_UNITS = {"word": WordAccuracy, "character": CharacterAccuracy}


def _check_transcript(data: dict) -> dict:
    if not isinstance(data.get("transcript"), str):
        raise ValueError('"transcript" must be a string')
    return _reasoned(data, "transcript", data["transcript"])


@register("speech_accuracy")
class SpeechAccuracy(JudgeMetric):
    """1 - error rate of the words spoken in the recordings the app returns, not below 0.

    The judge transcribes the audio among the output's attachments and is shown neither the
    input nor the expected words; code compares, by word or (for languages written without
    spaces) by character. The judge writes numbers as words, so expected must hold them as they
    are spoken: "nine", not "9". The value mixes mistakes of the speech with hearing mistakes
    of the judge. It says nothing about how the voice sounds.
    """

    prompt_file = "speech_accuracy"
    needs_expected = True

    def __init__(
        self,
        provider: "Provider | str",
        name: str | None = None,
        unit: str = "word",
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
    ) -> None:
        super().__init__(provider, name, lang, judge_params, prompt_version, prompt_sha256)
        if unit not in _UNITS:
            raise ValueError(f'unit must be "word" or "character", not {unit!r}')
        self.unit = unit
        self._counter = _UNITS[unit]()

    def blocker(self, case: TestCase) -> str | None:
        if reason := super().blocker(case):
            return reason
        # The judge writes "nine"; against "9" the score would say how it spells, not what it heard.
        if all(any(w[0].isdigit() for w in _word_list(answer)) for answer in _answers(case)):
            return 'expected holds figures: write numbers as they are spoken ("nine", not "9")'
        found = self._counter._compare(case, "")
        return found.reason if found.status == "invalid" else None

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        if not sample.attachments:
            return MetricResult(value=0, reason="the app returned no recording")
        recordings = [("output attachment", f) for f in sample.attachments if f.kind == "audio"]
        if not recordings:
            return invalid("no recording: the output has no audio attachment")
        task = self._prompt["task"]
        data = await self._judge(task, "items", recordings, _check_transcript, repeat)
        heard = data["transcript"].strip()
        result = self._counter._compare(case, heard)
        if result.status == "invalid":
            return result
        reason = f'heard "{heard}"' if heard else "no speech was heard"
        if result.reason:
            reason = f"{result.reason}; {reason}"
        reason = reason.encode("utf-8", "backslashreplace").decode("utf-8")[:_REASON_LIMIT]
        return result.model_copy(update={"reason": reason})

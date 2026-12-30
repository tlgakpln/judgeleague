"""The material a judge sees: blocks of untrusted data with a delimiter it cannot forge."""

import hashlib
import json
from collections.abc import Iterable, Sequence

from judgeleague.core.types import (
    Attachment,
    AudioPart,
    ImagePart,
    Sample,
    Step,
    TestCase,
    TextPart,
)
from judgeleague.metrics.reference import _answers

Block = tuple[str, str | Attachment]  # a label and a piece of the material to judge
_PARTS = {"image": ImagePart, "audio": AudioPart}


class JudgeError(Exception):
    """The judge gave no usable verdict."""


def is_video(files: Iterable[Attachment]) -> bool:
    """Whether these files hold frames of a video."""
    return any(file.at is not None for file in files)


def visible(files: Sequence[Attachment]) -> list[Attachment]:
    """The files a judge gets: next to its frames, the video itself is left out."""
    return [f for f in files if f.kind != "video"] if is_video(files) else list(files)


def _without_video(blocks: list[Block]) -> list[Block]:
    """visible() for blocks: frames in a message also stand for a video next to the case."""
    if not is_video(value for _, value in blocks if not isinstance(value, str)):
        return blocks
    return [(name, v) for name, v in blocks if isinstance(v, str) or v.kind != "video"]


def _moment(seconds: float) -> str:
    """12.5 as 00:12.5; hours only if there are any."""
    minutes, rest = divmod(round(seconds, 3), 60)
    hours, minutes = divmod(int(minutes), 60)
    text = f"{minutes:02d}:{rest:06.3f}".rstrip("0").rstrip(".")
    return f"{hours:d}:{text}" if hours else text


def _timed(blocks: Sequence[Block]) -> list[Block]:
    """Labels with the time of each frame; frames out of order would mix up two videos."""
    last: dict[str, float] = {}
    found: list[Block] = []
    for name, value in blocks:
        if not isinstance(value, str) and value.at is not None:
            if value.at <= last.get(name, -1):
                raise JudgeError(
                    f"the frames ({name}) are not in order of time; only one video can be judged"
                )
            last[name] = value.at
            name = f"{name}, frame at {_moment(value.at)}"
        found.append((name, value))
    return found


def _step_line(step: Step) -> str:
    data = step.model_dump(include={"kind", "name", "content"}, exclude_none=True)
    return json.dumps(data, ensure_ascii=False)


def step_blocks(steps: Sequence[Step]) -> list[Block]:
    """One numbered block per step, each followed by its attachments."""
    blocks: list[Block] = []
    for number, step in enumerate(steps, 1):
        blocks.append((f"step {number}", _step_line(step)))
        blocks += [(f"step {number} attachment", file) for file in visible(step.attachments)]
    return blocks


def input_blocks(case: TestCase) -> list[Block]:
    """The input of a case: one block, or one per message and part."""
    if isinstance(case.input, str):
        return [("input", case.input)]
    blocks: list[Block] = []
    for number, message in enumerate(case.input, 1):
        label = f"input message {number} ({message.role})"
        if isinstance(message.content, str):
            blocks.append((label, message.content))
        else:
            blocks += [
                (label, part.text if part.type == "text" else part.attachment)
                for part in message.content
            ]
    return blocks


def case_blocks(
    case: TestCase,
    sample: Sample,
    *,
    steps: bool = False,
    answers: Sequence[str] | None = None,
    output: bool = True,
) -> list[Block]:
    """Input, reference answers, output, their attachments and optionally the steps.

    answers replaces the case's reference answers ([] shows none); output=False hides the output.
    """
    files: list[Block] = [("input attachment", file) for file in case.attachments]
    blocks = _without_video([*input_blocks(case), *files])
    shown = _answers(case) if answers is None else answers
    blocks += [("reference answer", answer) for answer in shown]
    if output:
        blocks.append(("output", sample.output))
        blocks += [("output attachment", file) for file in visible(sample.attachments)]
    if steps:
        if sample.steps is None:
            raise JudgeError("the steps were not recorded")
        lines = [_step_line(step) for step in sample.steps]
        blocks.append(("steps", "\n".join(lines) or "(no steps)"))
        for number, step in enumerate(sample.steps, 1):
            for file in visible(step.attachments):  # each step may have a video of its own
                name = "step attachment" if file.at is None else f"step {number} attachment"
                blocks.append((name, file))
    return blocks


def render_blocks(blocks: Sequence[Block], reminder: str) -> tuple[str, str | list]:
    """Return the request's code and the user message that holds the data.

    The code is a hash of the data: the data cannot contain its own closing tag, and equal
    data still gives an equal request, so caching works.
    """
    blocks = _timed(blocks)
    data = [[name, v if isinstance(v, str) else v.model_dump()] for name, v in blocks]
    code = hashlib.sha256(json.dumps(data).encode("ascii")).hexdigest()[:16]
    pieces: list = []
    for name, value in blocks:
        opening, closing = f'<data-{code} name="{name}">', f"</data-{code}>"
        if isinstance(value, str):
            pieces.append(f"{opening}\n{value}\n{closing}")
        elif value.kind in _PARTS:
            pieces += [opening, _PARTS[value.kind](attachment=value), closing]
        else:
            raise JudgeError(f"the judge cannot read a {value.kind} attachment ({name})")
    pieces.append(reminder.strip())
    if all(isinstance(piece, str) for piece in pieces):
        return code, "\n\n".join(pieces)
    return code, [TextPart(text=p) if isinstance(p, str) else p for p in pieces]

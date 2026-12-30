"""The material a judge sees: blocks of untrusted data with a delimiter it cannot forge."""

import hashlib
import json
from collections.abc import Sequence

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


def _step_line(step: Step) -> str:
    data = step.model_dump(include={"kind", "name", "content"}, exclude_none=True)
    return json.dumps(data, ensure_ascii=False)


def step_blocks(steps: Sequence[Step]) -> list[Block]:
    """One numbered block per step, each followed by its attachments."""
    blocks: list[Block] = []
    for number, step in enumerate(steps, 1):
        blocks.append((f"step {number}", _step_line(step)))
        blocks += [(f"step {number} attachment", file) for file in step.attachments]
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
    blocks = input_blocks(case)
    blocks += [("input attachment", file) for file in case.attachments]
    shown = _answers(case) if answers is None else answers
    blocks += [("reference answer", answer) for answer in shown]
    if output:
        blocks.append(("output", sample.output))
        blocks += [("output attachment", file) for file in sample.attachments]
    if steps:
        if sample.steps is None:
            raise JudgeError("the steps were not recorded")
        lines = [_step_line(step) for step in sample.steps]
        blocks.append(("steps", "\n".join(lines) or "(no steps)"))
        blocks += [("step attachment", file) for step in sample.steps for file in step.attachments]
    return blocks


def render_blocks(blocks: Sequence[Block], reminder: str) -> tuple[str, str | list]:
    """Return the request's code and the user message that holds the data.

    The code is a hash of the data: the data cannot contain its own closing tag, and equal
    data still gives an equal request, so caching works.
    """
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

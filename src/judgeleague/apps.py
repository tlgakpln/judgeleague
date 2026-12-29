"""Ready-made apps to evaluate: a prompt template in front of a model."""

import re
from collections.abc import Awaitable, Callable
from typing import Any, cast

from judgeleague.core.runner import current_repeat
from judgeleague.core.types import Attachment, AudioPart, ImagePart, Message, TestCase, TextPart
from judgeleague.providers.base import Provider
from judgeleague.providers.factory import create_provider

_FIELD = re.compile(r"\{(input|contexts)\}")


def _fill(text: str, case: TestCase, question: str) -> str:
    """Replace {input} and {contexts} in one pass; every other brace stays as it is."""

    def value(match: re.Match) -> str:
        if match[1] == "input":
            return question
        if case.contexts is None:
            raise ValueError("the template uses {contexts} but the test case has none")
        return "\n\n".join(case.contexts)

    return _FIELD.sub(value, text)


def _part(file: Attachment) -> ImagePart | AudioPart:
    if file.kind == "image":
        return ImagePart(attachment=file)
    if file.kind == "audio":
        return AudioPart(attachment=file)
    raise ValueError(f"a prompt app can send images and audio, not {file.kind}: {file.uri}")


def _messages(case: TestCase, template: str, system: str | None) -> list[Message]:
    history: list[Message] = []
    media = []
    if isinstance(case.input, str):
        question = case.input
    else:
        *history, last = case.input
        if last.role != "user":
            raise ValueError("the last message of a chat input must come from the user")
        if isinstance(last.content, str):
            question = last.content
        else:
            question = "\n".join(p.text for p in last.content if p.type == "text")
            media = [part for part in last.content if part.type != "text"]
    media += [_part(file) for file in case.attachments]
    text = _fill(template, case, question)
    user = Message(role="user", content=[TextPart(text=text), *media] if media else text)
    if system is None:
        return [*history, user]
    return [Message(role="system", content=_fill(system, case, question)), *history, user]


def prompt_app(
    provider: Provider | str, template: str, system: str | None = None, **params: object
) -> Callable[[TestCase], Awaitable[dict]]:
    """An app that sends `template` to a model.

    Images and audio attached to the case go with it; a model that cannot read them fails.
    {input} and {contexts} are filled from the test case, in the template and in `system`.
    For a chat input the template replaces the last user message. params go to every call.
    """
    if "{input}" not in template:
        raise ValueError("the template must contain {input}, or the question is never sent")
    model = create_provider(provider) if isinstance(provider, str) else provider

    async def app(case: TestCase) -> dict:
        messages = _messages(case, template, system)
        completion = await model.complete(messages, repeat=current_repeat(), **params)
        metadata = {"model": completion.model}
        if completion.stop_reason != "stop":
            metadata["stop_reason"] = completion.stop_reason
        return {"output": completion.text, "cost_usd": completion.cost_usd, "metadata": metadata}

    # Lets evaluate() tell before any call whether a cost limit can work.
    cast(Any, app).priced = getattr(model, "_price", ()) is not None
    return app

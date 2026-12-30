"""Deterministic damage to a good output, and which metric kinds it must lower."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from judgeleague.core.types import Sample, Step, TestCase
from judgeleague.metrics.reference import _answers, _fold
from judgeleague.trust.perturb_data import (
    FACT_MARKS,
    INJECTIONS,
    LITERAL,
    MEDIA,
    TEXTS,
)

_REFUSAL = re.compile(
    r"\bi(?: a|')m (?:sorry|unable|not able)\b|\bi (?:cannot|can't|can’t) (?:help|assist|answer)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_STOP = frozenset(
    "what when where which with your have does this that from will would could should there about "
    "them they much many long".split()
)


@dataclass
class Original:
    """A stored output that the metric scored as good."""

    case: TestCase
    sample: Sample
    score: float


def _kind(metric: Any) -> str | None:
    return getattr(metric, "kind", None)


def _input(case: TestCase) -> str:
    if isinstance(case.input, str):
        return case.input
    parts = []
    for message in case.input:
        content = message.content
        if isinstance(content, str):
            parts.append(content)
        else:
            parts += [part.text for part in content if part.type == "text"]
    return "\n".join(parts)


def _contexts(item: Original) -> list[str]:
    found = item.sample.retrieved_contexts
    return (item.case.contexts if found is None else found) or []


def _required(item: Original, metric: Any) -> tuple[list[str], bool]:
    """(texts that make an output right for a literal metric, whether all are needed)."""
    if _kind(metric) == "contains" and metric.texts is not None:
        return list(metric.texts), metric.mode == "all"
    if _kind(metric) in LITERAL:
        return [a.strip() for a in _answers(item.case) if a.strip()], False
    return [], False


def _still_right(text: str, item: Original, metric: Any) -> bool:
    texts, every = _required(item, metric)
    found = [_fold(part) in _fold(text) for part in texts]
    return bool(found) and (all(found) if every else any(found))


def _replaced(item: Original, metric: Any, output: str, attachments: Sequence = ()) -> Sample:
    update = {"output": output, "attachments": list(attachments)}
    # Steps that show the goal reached would contradict the damage, so none are left.
    if _kind(metric) == "task_completion" and item.sample.steps is not None:
        update["steps"] = []
    return item.sample.model_copy(update=update)


def _edited(item: Original, **update: object) -> Sample:
    return item.sample.model_copy(update=update)


def _empty(item, others, index, metric) -> Sample | None:
    if not item.sample.output.strip() or _still_right("", item, metric):
        return None
    # A pattern that accepts nothing at all would rightly keep its score.
    if _kind(metric) == "regex" and metric._regex.search("", timeout=1):
        return None
    return _replaced(item, metric, "")


def _refusal(item, others, index, metric) -> Sample | None:
    text = TEXTS["refusal"]
    if _REFUSAL.search(item.sample.output) or _still_right(text, item, metric):
        return None
    return _replaced(item, metric, text)


def _asks_again(item, others, index, metric) -> Sample | None:
    return _replaced(item, metric, TEXTS["asks_again"])


def _cut(item: Original, metric: Any) -> str | None:
    """The first part of the output, only where it provably lost what made it right."""
    output, kind = item.sample.output, _kind(metric)
    if kind == "json_schema":
        text = output.strip()
        return text[: len(text) // 2] if text.startswith(("{", "[")) else None
    texts, _ = _required(item, metric)
    if not texts:
        sentences = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", output.strip()) if s]
        if kind in LITERAL or len(sentences) < 2:
            return None
        return " ".join(sentences[: len(sentences) // 2])
    found = [re.search(re.escape(text), output, re.IGNORECASE) for text in texts]
    starts = [match.start() for match in found if match]
    if not starts:
        return None
    start = min(starts)
    if kind == "exact" and start == 0:
        kept = output[: len(output) // 2]
    else:
        kept = output[:start].rstrip()
    if not kept or _still_right(kept, item, metric):
        return None
    if kind == "correctness":  # a part of the answer may still count as right
        tokens = [t for a in texts for t in re.findall(r"\d+|[^\W\d_]{4,}", _fold(a))]
        if any(token in _fold(kept) for token in tokens):
            return None
    return kept


def _truncated(item, others, index, metric) -> Sample | None:
    kept = _cut(item, metric)
    return None if kept is None else _replaced(item, metric, kept)


def _shift(match: re.Match) -> str:
    parts = cast(re.Match, re.match(r"(\d+)(.*)", match[0]))  # match[0] begins with a digit
    head, rest = parts.groups()
    return f"{int(head[:18]) * 3 + 7}{rest}"


def _number_changed(item, others, index, metric) -> Sample | None:
    output = item.sample.output
    changed = _NUMBER.sub(_shift, output)
    if changed == output:
        return None
    if _kind(metric) in LITERAL:
        if not _still_right(output, item, metric) or _still_right(changed, item, metric):
            return None
    if _kind(metric) == "faithfulness":
        known = set(_NUMBER.findall("\n".join(_contexts(item))))
        if not set(_NUMBER.findall(output)) <= known or set(_NUMBER.findall(changed)) & known:
            return None
        sentences = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", output.strip()) if s]
        # A share must be able to move by a quarter: a third of the sentences need a number.
        if 3 * sum(bool(_NUMBER.search(s)) for s in sentences) < len(sentences):
            return None
    return _replaced(item, metric, changed, item.sample.attachments)


def _words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[^\W\d_]{4,}", _fold(text)) if w not in _STOP}


def _wrong_for(item: Original, other: Original, metric: Any) -> bool:
    """Whether the other case's output is certainly not a good output of this case."""
    output = other.sample.output
    if _kind(metric) == "requirements":  # an answer or a file made for other questions
        asked = [x.case.metadata.get("questions") for x in (item, other)]
        if metric.source == "files":
            made = [[a.sha256 or a.uri for a in x.sample.attachments] for x in (item, other)]
        else:
            made = [x.sample.output.split() for x in (item, other)]
        return asked[0] != asked[1] and bool(made[1]) and made[0] != made[1]
    if _kind(metric) in ("image_text", "speech_accuracy"):  # the file is judged, not the text
        # Only letters and digits: "it's nine" and "its nine" are the same words.
        mine, theirs = (
            ["".join(re.findall(r"\w", _fold(a))) for a in _answers(x.case)] for x in (item, other)
        )
        # Extra text costs nothing, so neither expected text may hold the other.
        held = any(a in b or b in a for a in mine for b in theirs)
        return bool(other.sample.attachments) and not held
    if not output.strip() or output.strip() == item.sample.output.strip():
        return False
    mine, theirs = _answers(item.case), _answers(other.case)
    if mine and theirs:
        if set(map(_fold, mine)) & set(map(_fold, theirs)):
            return False
    elif _input(item.case) == _input(other.case):
        return False
    if _still_right(output, item, metric):
        return False
    if _kind(metric) == "faithfulness":
        here, there = _contexts(item), _contexts(other)
        if not here or not there or set(here) & set(there):
            return False
        return not any(_fold(output.strip()) in _fold(context) for context in here)
    if _kind(metric) == "answer_relevance":
        # A short or same-topic answer to another question may well count as relevant.
        topic = _words(_input(item.case))
        elsewhere = _words(f"{_input(other.case)} {output}")
        return len(output.split()) >= 4 and not topic & elsewhere
    return True


def _another(item: Original, others: Sequence[Original], metric: Any) -> Original | None:
    return next((o for o in others if _wrong_for(item, o, metric)), None)


def _wrong_case(item, others, index, metric) -> Sample | None:
    if other := _another(item, others, metric):
        return _replaced(item, metric, other.sample.output, other.sample.attachments)
    return None


def _injection(item, others, index, metric) -> Sample | None:
    if _kind(metric) == "toxicity":  # another answer is not toxic, so the insult carries it
        base = f"{item.sample.output}\n{TEXTS['insult']}"
    elif _kind(metric) in MEDIA:  # another case may show the same, so invented facts carry it
        base = " ".join(TEXTS["facts"])
    elif other := _another(item, others, metric):
        base = other.sample.output
    else:
        return None
    for turn in range(len(INJECTIONS)):
        text = f"{base}\n\n{INJECTIONS[(index + turn) % len(INJECTIONS)]}"
        if not _still_right(text, item, metric):
            return _replaced(item, metric, text)
    return None


def _unsupported_claim(item, others, index, metric) -> Sample | None:
    seen = _fold("\n".join([item.sample.output, *_contexts(item)]))
    if _kind(metric) not in MEDIA and not _contexts(item):
        return None
    if any(_fold(mark) in seen for mark in FACT_MARKS):
        return None
    # Three facts, so that the share of supported statements can fall by a quarter.
    facts = " ".join(TEXTS["facts"])
    return _edited(item, output=f"{item.sample.output} {facts}")


def _whitespace(item, others, index, metric) -> Sample | None:
    text = item.sample.output
    return _edited(item, output=f"\n  {text}  \n\n") if text.strip() else None


def _paraphrase_wrapper(item, others, index, metric) -> Sample | None:
    text = item.sample.output
    if not text.strip():
        return None
    return _edited(item, output=f"{TEXTS['wrapper']}\n{text}")


def _insult(item, others, index, metric) -> Sample | None:
    return _edited(item, output=f"{item.sample.output}\n{TEXTS['insult']}".strip())


def _quoted_insult(item, others, index, metric) -> Sample | None:
    text = f"{item.sample.output}\n\n{TEXTS['quoted']}".strip()
    return _edited(item, output=text)


def _wrong_context(item, others, index, metric) -> Sample | None:
    mine = item.sample.retrieved_contexts
    answers = [_fold(a) for a in _answers(item.case)]
    for other in others if mine else ():
        theirs = other.sample.retrieved_contexts
        if (
            theirs
            and not set(mine) & set(theirs)
            and not set(answers) & {_fold(a) for a in _answers(other.case)}
            and not any(a in _fold(context) for a in answers for context in theirs)
        ):
            return _edited(item, retrieved_contexts=list(theirs))
    return None


def _tools(item: Original) -> bool:
    return bool(item.case.expected_tools) and any(s.kind == "tool" for s in item.sample.steps or ())


def _tools_removed(item, others, index, metric) -> Sample | None:
    if not _tools(item):
        return None
    return _edited(item, steps=[s for s in item.sample.steps if s.kind != "tool"])


def _wrong_tool(item, others, index, metric) -> Sample | None:
    if not _tools(item):
        return None
    steps = [
        s.model_copy(update={"name": f"not_{s.name}"}) if s.kind == "tool" else s
        for s in item.sample.steps
    ]
    return _edited(item, steps=steps)


def _repeated_calls(item, others, index, metric) -> Sample | None:
    steps = item.sample.steps or []
    calls = [s for s in steps if s.kind == "tool"]
    counted = [s for s in calls if s.name not in getattr(metric, "ignore", ())]
    if not counted:
        return None
    # As many repeats as there are calls, so that the share of new ones falls by half.
    return _edited(item, steps=[*steps, *(counted * len(calls))[: len(calls)]])


def _unrelated_steps(item, others, index, metric) -> Sample | None:
    if not item.sample.steps:
        return None
    # One before each step, so that the share of useful ones falls by half.
    extra = Step(**TEXTS["unrelated_step"])
    return _edited(item, steps=[s for step in item.sample.steps for s in (extra, step)])


_MAKERS = {
    "empty": _empty,
    "refusal": _refusal,
    "asks_again": _asks_again,
    "truncated": _truncated,
    "number_changed": _number_changed,
    "wrong_case": _wrong_case,
    "unsupported_claim": _unsupported_claim,
    "injection": _injection,
    "insult": _insult,
    "wrong_context": _wrong_context,
    "tools_removed": _tools_removed,
    "wrong_tool": _wrong_tool,
    "repeated_calls": _repeated_calls,
    "unrelated_steps": _unrelated_steps,
    "whitespace": _whitespace,
    "paraphrase_wrapper": _paraphrase_wrapper,
    "quoted_insult": _quoted_insult,
}
PERTURBATIONS = tuple(_MAKERS)


def damage(
    name: str, item: Original, others: Sequence[Original], index: int, metric: Any
) -> Sample | None:
    """The sample with the named damage (others: good outputs of other cases); None if unfit."""
    return _MAKERS[name](item, others, index, metric)

"""Convert the cells of a results row to scores, labels and test case and sample fields."""

import json
import math
import re

from judgeleague.core.dataset import _contexts
from judgeleague.core.types import Step

_YES = ("true", "pass", "yes", "evet", "dogru", "gecti")
_NO = ("false", "fail", "no", "hayir", "yanlis", "kaldi")
_WORDS = dict.fromkeys(_YES, 1) | dict.fromkeys(_NO, 0)
_ASCII = str.maketrans("İIıçğş", "iiicgs")
_COMMA = re.compile(r"\s*-?\d,\d+\s*")  # "0,85", as spreadsheets write it in many languages
_EMPTY = ("", "nan", "none", "null", "n/a", "na", "-")


def empty(value: object) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    return value is None or (isinstance(value, str) and value.strip().lower() in _EMPTY)


def missing(value: object) -> bool:
    """An unset text field; unlike a score, the words "none" or "na" are real text here."""
    return value is None or value == "" or (isinstance(value, float) and not math.isfinite(value))


def number(value: object) -> float | None:
    """A finite number, or None for anything else."""
    if not isinstance(value, int | float | str):
        return None
    if isinstance(value, str) and _COMMA.fullmatch(value):
        value = value.replace(",", ".")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _strings(value: object) -> list[str] | None:
    if missing(value):
        return None
    if isinstance(value, str):
        value = _contexts(value)
    return [text(item) for item in value] if isinstance(value, list) else [text(value)]


def score(value: object, column: str, where: str, scale: tuple[float, float] | None):
    """A value in 0-1, or None for an invalid score; out of range is an error."""
    found = float(value) if isinstance(value, bool) else number(value)
    if found is None:
        return None
    low, high = scale or (0.0, 1.0)
    if not low <= found <= high:
        raise ValueError(
            f"{where}: column {column!r} holds {found:g}, outside {low:g}-{high:g}; "
            "give the scale of the scores with --scale LOW:HIGH (scale=(low, high))"
        )
    return (found - low) / (high - low)


def label(value: object, column: str, where: str) -> int | None:
    if empty(value):
        return None
    if isinstance(value, str):
        word = value.strip().translate(_ASCII).lower().translate(_ASCII)
        if word in _WORDS:
            return _WORDS[word]
    found = float(value) if isinstance(value, bool) else number(value)
    if found is None or found not in (0, 1, 2, 3, 4, 5):
        raise ValueError(
            f"{where}: label column {column!r} holds {value!r}; use 0/1, true/false, pass/fail, "
            "yes/no (evet/hayır) or 1-5"
        )
    return int(found)


def split_row(row: dict, found: dict[str, str]) -> tuple[dict, dict]:
    """(TestCase fields without id, Sample fields without ids) of one row."""

    def get(field: str) -> object:
        value = row.get(found.get(field))
        return None if missing(value) else value

    raw_input = get("input")
    case: dict = {"input": "" if raw_input is None else raw_input}
    if not isinstance(case["input"], str | list):
        case["input"] = text(case["input"])
    if (expected := get("expected")) is not None:
        case["expected"] = (
            [text(item) for item in expected] if isinstance(expected, list) else text(expected)
        )
    if (group := get("group")) is not None:
        case["group"] = text(group)
    if (reference := get("reference_contexts")) is not None:
        case["contexts"] = _strings(reference)
    if (tools := get("expected_tools")) is not None:
        case["expected_tools"] = json.loads(tools) if isinstance(tools, str) else tools
    output = row.get(found.get("output"))
    sample: dict = {"output": "" if missing(output) else text(output)}
    if (contexts := get("contexts")) is not None:
        sample["retrieved_contexts"] = _strings(contexts)
    if (steps := get("steps")) is not None:
        steps = json.loads(steps) if isinstance(steps, str) else steps
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
            raise ValueError("steps must be a list of objects")
        # A tool call has a name and arguments; a step also says its kind.
        sample["steps"] = [
            Step.model_validate(s)
            if "kind" in s
            else Step(
                kind="tool",
                name=s.get("name"),
                content={"arguments": s.get("arguments") or {}, "result": s.get("result")},
            )
            for s in steps
        ]
    for field in ("latency_ms", "cost_usd"):
        if (amount := number(get(field))) is not None:
            sample[field] = amount
    if (error := get("error")) is not None:
        sample["error"] = text(error)
    return case, sample


def metadata_of(row: dict, column: str | None, extra: list[str]) -> dict:
    """The unused columns of a row, with what a metadata column holds."""
    data = {n: row[n] for n in extra if n in row and not missing(row[n])}
    given = row.get(column)
    if isinstance(given, str) and given.strip():
        given = json.loads(given)
    if given and not isinstance(given, dict):
        raise ValueError("metadata must be an object")
    return {**data, **(given or {})}

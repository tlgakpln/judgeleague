"""Read observations and scores returned by Langfuse's public API; Langfuse is not imported."""

import re
from pathlib import Path

from judgeleague.importers.traces import HUMAN, millis, parsed, records, table
from judgeleague.importers.values import number

_JUDGES = {"ANNOTATION": HUMAN, "EVAL": "langfuse-eval"}  # API: whoever sent it, unknown


def _snake(record: dict) -> dict:
    """Keys as the SDK's models name them, from the API's camelCase or a model_dump()."""
    return {re.sub(r"(?<=[a-z])([A-Z])", r"_\1", k).lower(): v for k, v in record.items()}


def _is_observation(record: dict) -> bool:
    return "type" in record and "trace_id" in record and "start_time" in record


def _is_score(record: dict) -> bool:
    return {"data_type", "source", "name", "value"} <= set(record)


def matches(path: Path, encoding: str) -> bool:
    """True for a file of Langfuse observations."""
    if path.suffix.lower() not in (".json", ".jsonl"):
        return False
    try:
        found = map(_snake, records(path, encoding, 1000))
        return any(_is_observation(r) and {"id", "project_id"} <= set(r) for r in found)
    except ValueError:  # the generic reader says what is wrong
        return False


def _documents(output: object) -> list[str] | None:
    """A retriever's output: texts, documents with their text, or one plain text."""
    output = parsed(output)
    if output in (None, ""):
        return None
    items = output if isinstance(output, list) else [output]
    texts = []
    for item in items:
        if isinstance(item, dict):
            item = next((item[k] for k in ("page_content", "content", "text") if k in item), item)
        if not isinstance(item, str):
            return None
        texts.append(item)
    return texts


def _span(record: dict) -> dict:
    kind = str(record["type"]).lower()
    metadata = parsed(record.get("metadata"))
    cost = number(record.get("total_cost"))
    if cost is None:
        cost = number((record.get("cost_details") or {}).get("total"))
    error = None
    if record.get("level") == "ERROR":
        error = str(record.get("status_message") or "error")
    return {
        "trace": record["trace_id"],
        "id": record["id"],
        "parent": record.get("parent_observation_id") or None,
        "kind": kind,
        "name": record.get("name") or kind,
        "start": millis(record.get("start_time")),
        "end": millis(record.get("end_time")),
        "error": error,
        "input": record.get("input"),
        "output": record.get("output"),
        "contexts": _documents(record.get("output")) if kind == "retriever" else None,
        "cost": cost,
        "metadata": metadata if isinstance(metadata, dict) else {},
    }


def _mark(record: dict) -> dict | None:
    """A score of a trace or observation; None for one of a session or experiment."""
    subject = _snake(record.get("subject") or {})
    kind = subject.get("kind")
    if kind not in ("trace", "observation"):
        return None
    observation = subject.get("id") if kind == "observation" else None
    return {
        "trace": subject.get("id") if kind == "trace" else subject.get("trace_id"),
        "span": observation,
        "name": str(record["name"]),
        "judge": _JUDGES.get(record["source"], "unknown"),
        "value": record["value"],
        "time": millis(record.get("timestamp")),
    }


def read(
    path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None
) -> tuple[list[str], list[tuple[str, dict]], dict]:
    """(column names, rows, options of files.build) of observations and scores."""
    if columns:
        raise ValueError("Langfuse records have fixed field names: no column mapping")
    spans, marks, notes = [], [], []
    unknown = elsewhere = prose = sent = unread = 0
    try:
        for record in map(_snake, records(path, encoding)):
            if _is_observation(record):
                if not record["trace_id"]:
                    unknown += 1
                    continue
                spans.append(_span(record))
                if spans[-1]["kind"] == "retriever" and record.get("output"):
                    unread += spans[-1]["contexts"] is None
            elif _is_score(record):
                if str(record["data_type"]).upper() in ("TEXT", "CORRECTION"):
                    prose += 1
                elif mark := _mark(record):
                    marks.append(mark)
                    sent += record["source"] == "API"
                else:
                    elsewhere += 1
            else:
                unknown += 1
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"not the expected Langfuse layout: {error!r}") from None
    if not spans:
        raise ValueError("no Langfuse observations in the file")
    if all(s["input"] in (None, "") for s in spans):
        raise ValueError("no observation has an input; request them with fields=core,basic,io")
    for count, text in (
        (unknown, "record(s) are neither observations of a trace nor scores"),
        (elsewhere, "score(s) have no trace or observation as subject; use fields=subject"),
        (prose, "text or correction score(s) are not read"),
        (sent, "score(s) came through the API: who made them is unknown, so they are unchecked"),
        (unread, "retriever output(s) are not texts or documents; their contexts are not read"),
    ):
        if count:
            notes.append(f"{count} {text}")
    return table(spans, marks, scores, notes)

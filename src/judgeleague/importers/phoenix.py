"""Read spans and annotations exported from Arize Phoenix; Phoenix is not imported."""

import json
import re
from pathlib import Path
from typing import Any

from judgeleague.importers.traces import HUMAN, millis, parsed, records, table
from judgeleague.importers.values import empty, number

_DOCUMENT = re.compile(r"retrieval\.documents\.(\d+)\.document\.content")


def _is_span(record: dict) -> bool:
    context = record.get("context")
    return "span_kind" in record and (
        "context.span_id" in record or isinstance(context, dict) and "span_id" in context
    )


def matches(path: Path, encoding: str) -> bool:
    """True for a file of Phoenix spans."""
    if path.suffix.lower() not in (".json", ".jsonl", ".csv"):
        return False
    try:
        return any(map(_is_span, records(path, encoding, 1000)))
    except ValueError:  # the generic reader says what is wrong
        return False


def _attributes(record: dict) -> dict:
    """Flat attributes, from a dataframe's "attributes.x" columns or a span's own mapping."""
    found = {k[11:]: v for k, v in record.items() if k.startswith("attributes.")}
    found.update(record.get("attributes") or {})
    return {k: v for k, v in found.items() if not empty(v) or v in ("None", "null", "-", "NA")}


def _metadata(attributes: dict) -> dict:
    value = attributes.get("metadata")
    if isinstance(value := parsed(value), dict):
        return value
    return {k[9:]: v for k, v in attributes.items() if k.startswith("metadata.")}


def _documents(attributes: dict) -> list[str] | None:
    listed = parsed(attributes.get("retrieval.documents"))
    if isinstance(listed, list):
        found: list = [d.get("document.content") for d in listed if isinstance(d, dict)]
    else:
        numbered = {
            int(m[1]): v for k, v in attributes.items() if (m := _DOCUMENT.fullmatch(str(k)))
        }
        found = [numbered[i] for i in sorted(numbered)]
    found = [text for text in found if isinstance(text, str)]
    return found or None


def _span(record: dict) -> dict:
    context = record.get("context") or {}
    attributes = _attributes(record)
    kind = str(record.get("span_kind") or "").lower()
    error = None
    if str(record.get("status_code")).upper() == "ERROR":
        error = str(record.get("status_message") or "error")
    return {
        "trace": record.get("context.trace_id") or context.get("trace_id"),
        "id": record.get("context.span_id") or context.get("span_id"),
        "parent": record.get("parent_id") or None,
        "kind": kind,
        "name": attributes.get("tool.name") or record.get("name"),
        "start": millis(record.get("start_time")),
        "end": millis(record.get("end_time")),
        "error": error,
        "input": attributes.get("input.value"),
        "output": attributes.get("output.value"),
        "contexts": _documents(attributes) if kind == "retriever" else None,
        "cost": number(attributes.get("llm.cost.total")),
        "metadata": _metadata(attributes),
    }


def _mark(record: dict) -> dict:
    result: Any = parsed(record.get("result")) or {}
    score = result.get("score", record.get("result.score"))
    word = result.get("label", record.get("result.label"))
    kind = str(record.get("annotator_kind")).upper()
    metadata = parsed(record.get("metadata"))
    model = metadata.get("model") if isinstance(metadata, dict) else None
    judges = {"HUMAN": HUMAN, "CODE": None, "LLM": "phoenix-llm", "AGENT": "phoenix-agent"}
    judge = judges.get(kind, "unknown")
    if judge not in (HUMAN, None) and isinstance(model, str) and model:
        judge = model
    return {
        "trace": None,
        "span": record.get("span_id"),
        "name": str(record.get("annotation_name") or record.get("name")),
        "judge": judge,
        "value": word if empty(score) else score,
        "time": millis(record.get("updated_at")),
    }


def read(
    path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None
) -> tuple[list[str], list[tuple[str, dict]], dict]:
    """(column names, rows, options of files.build) of exported spans and annotations."""
    if columns:
        raise ValueError("Phoenix spans have fixed field names: no column mapping")
    spans, marks, unknown = [], [], 0
    try:
        for record in records(path, encoding):
            if _is_span(record):
                spans.append(_span(record))
            elif "annotator_kind" in record and record.get("span_id"):
                marks.append(_mark(record))
            else:
                unknown += 1
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"not the expected Phoenix layout: {error!r}") from None
    if not spans:
        raise ValueError("no Phoenix spans in the file")
    if any(s["trace"] is None or s["id"] is None for s in spans):
        raise ValueError("a span has no trace id or span id")
    notes = [f"{unknown} record(s) are neither spans nor span annotations"] if unknown else []
    if not marks:
        notes.append(
            "no annotations in the file; append them to the spans' JSON lines to read them"
        )
    return table(spans, marks, scores, notes)

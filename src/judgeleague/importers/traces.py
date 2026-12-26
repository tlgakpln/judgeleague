"""One sample per recorded trace: the mapping shared by the Langfuse and Phoenix importers."""

import ast
import csv
import io
import json
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

from judgeleague.core.dataset import _read_jsonl
from judgeleague.importers.values import label, number

# Of several annotations of one name on a trace's sample, who scored decides the column.
HUMAN = "human"  # becomes a label; any other judge is a score, None means computed by code


def records(path: Path, encoding: str, limit: int | None = None) -> list[dict]:
    """The objects of a .json, .jsonl or .csv export; {"data": [...]} pages are unpacked.

    limit reads only that many lines of .jsonl and .csv, enough to recognise a file.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        csv.field_size_limit(2**31 - 1)
        # pandas writes the index and the column of the span id under the same name.
        reader = csv.DictReader(io.StringIO(path.read_text(encoding), newline=""))
        found: Any = list(islice(reader, limit))
    elif suffix == ".jsonl":
        found = [item for _, item in islice(_read_jsonl(path, encoding), limit)]
    elif suffix == ".json":
        found = json.loads(path.read_text(encoding))
        if isinstance(found, dict) and found and all(isinstance(v, dict) for v in found.values()):
            raise ValueError('a table by columns; save it with to_json(orient="records")')
        found = found if isinstance(found, list) else [found]
    else:
        raise ValueError(f"unsupported trace format {suffix!r}; use .json, .jsonl or .csv")
    flat: list[dict] = []
    for item in found:
        if not isinstance(item, dict):
            raise ValueError("expected objects with named fields")
        flat += item["data"] if isinstance(item.get("data"), list) else [item]
    if not all(isinstance(item, dict) for item in flat):
        raise ValueError("expected objects with named fields")
    return flat


def parsed(value: object) -> object:
    """A list or object written as JSON or, by pandas in a CSV, as Python text."""
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        for parse in (json.loads, ast.literal_eval):
            try:
                return parse(value)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                pass
    return value


def millis(value: object) -> float | None:
    """Milliseconds since 1970 from a time as text or as pandas' epoch milliseconds."""
    if (found := number(value)) is not None:
        return found
    if isinstance(value, str) and value:
        return datetime.fromisoformat(value).timestamp() * 1000
    return None


def _text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _step(span: dict, origin: float | None) -> dict:
    arguments = parsed(span["input"])
    if arguments in (None, ""):
        arguments = {}
    elif not isinstance(arguments, dict):
        arguments = {"input": arguments}
    step = {
        "kind": "tool",
        "name": span["name"],
        "content": {"arguments": arguments, "result": parsed(span["output"])},
    }
    if origin is not None and span["start"] is not None:
        step["t_ms"] = max(0.0, span["start"] - origin)
    return step


def _row(spans: list[dict], root: dict) -> dict:
    """The fields of the sample that one trace's spans make."""
    row: dict[str, Any] = {
        "input": _text(root["input"]),
        "output": "" if root["output"] is None else _text(root["output"]),
        "metadata": {**root["metadata"], "trace_id": root["trace"]},
    }
    found = [s["contexts"] for s in spans if s["kind"] == "retriever" and s["contexts"] is not None]
    if found:
        row["contexts"] = [text for contexts in found for text in contexts]
    if tools := [s for s in spans if s["kind"] == "tool"]:
        row["steps"] = [_step(s, root["start"]) for s in tools]
    if root["start"] is not None and root["end"] is not None:
        row["latency_ms"] = max(0.0, root["end"] - root["start"])
    if costs := [s["cost"] for s in spans if s["cost"] is not None]:
        row["cost_usd"] = sum(costs)
    if root["error"] is not None:
        row["error"] = root["error"]
    return row


def _traces(spans: list[dict], notes: list[str]) -> list[tuple[list[dict], dict]]:
    """(spans in time order, root span) of every trace that can be a sample."""
    grouped: dict[str, list[dict]] = {}
    for span in spans:
        grouped.setdefault(span["trace"], []).append(span)
    found, rootless, silent = [], 0, 0
    for group in grouped.values():
        group.sort(key=lambda s: s["start"] or 0)
        ids = {s["id"] for s in group}
        roots = [s for s in group if s["parent"] not in ids]
        rootless += all(s["parent"] for s in roots)
        root = next((s for s in roots if not s["parent"]), roots[0] if roots else group[0])
        if root["input"] in (None, ""):
            silent += 1
        else:
            found.append((group, root))
    if rootless:
        notes.append(
            f"{rootless} trace(s) have no root span in the file; the earliest span whose parent "
            "is missing stands for each"
        )
    if silent:
        notes.append(f"{silent} trace(s) left out: the root span has no input")
    if not found:
        raise ValueError("no trace with an input on its root span")
    found.sort(key=lambda item: item[1]["start"] or 0)
    return found


def _value(mark: dict) -> object:
    """A score cell: a number, a boolean or a pass/fail word; else None."""
    value = mark["value"]
    if isinstance(value, bool) or number(value) is not None:
        return value
    try:
        return label(value, "", "")
    except ValueError:
        return None


def _marks(traces: list, marks: list[dict], notes: list[str]) -> list[dict]:
    """Per trace {(name, human): mark}; the root span's mark wins, else the latest one."""
    owner = {s["id"]: i for i, (group, _) in enumerate(traces) for s in group}
    by_trace = {root["trace"]: i for i, (_, root) in enumerate(traces)}
    chosen: list[dict] = [{} for _ in traces]
    lost = twice = 0
    for mark in sorted(marks, key=lambda m: m["time"] or 0):
        index = by_trace.get(mark["trace"]) if mark["trace"] else owner.get(mark["span"])
        if index is None:
            lost += 1
            continue
        key = (mark["name"], mark["judge"] == HUMAN)
        root = traces[index][1]["id"]
        if old := chosen[index].get(key):
            twice += 1
            if old["span"] in (None, root) and mark["span"] not in (None, root):
                continue
        chosen[index][key] = mark
    if lost:
        notes.append(f"{lost} annotation(s) or score(s) belong to no trace in the file")
    if twice:
        notes.append(
            f"{twice} annotation(s) or score(s) repeat a name on one trace: the one on the root "
            "span, else the latest, is used"
        )
    return chosen


def table(
    spans: list[dict],
    marks: list[dict],
    scores: list[str] | None,
    notes: list[str],
) -> tuple[list[str], list[tuple[str, dict]], dict]:
    """(column names, rows, options of files.build) of spans and their annotations.

    A span is {trace, id, parent, kind, name, start, end, error, input, output, contexts, cost,
    metadata}; a mark is {trace or span, name, judge, value, time}. scores None reads every
    score of an evaluator or code, [] none; human marks of the same name become labels.
    """
    traces = _traces(spans, notes)
    chosen = _marks(traces, marks, notes)
    values: dict[str, dict[int, object]] = {}
    humans: dict[str, dict[int, int]] = {}
    judges: dict[str, str | None] = {}
    unread: Counter = Counter()
    for index, found in enumerate(chosen):
        for (name, human), mark in found.items():
            value = _value(mark)
            if human:
                try:
                    given = None if value is None else label(value, name, name)
                except ValueError:
                    given = None
                if given is None:
                    unread[name] += 1
                else:
                    humans.setdefault(name, {})[index] = given
            else:
                values.setdefault(name, {})[index] = value
                judges[name] = judges.get(name) or mark["judge"]
    for name, count in unread.items():
        notes.append(f"{count} human value(s) of {name!r} are not 0/1, 1-5 or pass/fail; left out")
    for name, cells in list(values.items()):
        if all(value is None for value in cells.values()):
            notes.append(f"{name!r} has no number or pass/fail value; not used as a score")
            del values[name]
    if clash := [n for n in values if n in ("input", "output", "contexts", "metadata", "error")]:
        raise ValueError(f"score names {clash} clash with field names")
    wanted = list(values) if scores is None else scores
    if not values:
        notes.append("no score from an evaluator or code: score the traces with --rejudge")
    for name, cells in values.items():
        if name in wanted and len(cells) < len(traces):
            notes.append(f"{name}: scored on {len(cells)} of {len(traces)} traces")
    # With no scores asked for (to score again), every human label is kept for the new metrics.
    labelled = [n for n in humans if scores == [] or n in wanted]
    rows = []
    for index, (group, root) in enumerate(traces):
        row = _row(group, root)
        row |= {name: values[name][index] for name in wanted if index in values.get(name, ())}
        row |= {f"human:{n}": humans[n][index] for n in labelled if index in humans[n]}
        rows.append((f"trace {root['trace']}", row))
    if alone := sorted(set(humans) - set(labelled)):
        notes.append(
            f"human annotations without an automated score of the same name: {', '.join(alone)}; "
            "--rejudge with a metric of that name compares it with them"
        )
    names = list(dict.fromkeys(name for _, row in rows for name in row))
    options = {
        "scores": wanted,
        "columns": {},
        "judges": judges,
        "labels": {n: f"human:{n}" for n in labelled},
        "notes": notes,
        "sparse": True,
    }
    return names, rows, options

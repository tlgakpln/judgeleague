"""Turn rows of any tool's CSV or JSONL results into a Run and human labels."""

import hashlib
import json
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from judgeleague.core.dataset import _ALIASES, _content_id, _read_csv, _read_jsonl
from judgeleague.core.lockfile import dataset_hash
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.importers.values import (
    empty,
    label,
    metadata_of,
    missing,
    number,
    score,
    split_row,
    text,
)

MAX_BYTES = 200_000_000
FIELDS = (
    "id",
    "input",
    "output",
    "expected",
    "contexts",
    "reference_contexts",
    "steps",
    "expected_tools",
    "group",
    "metadata",
    "latency_ms",
    "cost_usd",
    "error",
)
_OUTPUT = ("response", "actual_output", "completion", "model_output", "generated_answer")
# Numeric columns with these names are bookkeeping, not scores.
_NOT_SCORES = re.compile(
    r"(^|_)(temperature|top_p|top_k|seed|index|idx|run|repeat|rank|tokens?|count|latency|cost|"
    r"duration|length|turn)(_|$)|^unnamed|^$",
    re.IGNORECASE,
)
_LABEL_NAME = re.compile(r"human|label|annotat|gold|rating", re.IGNORECASE)


def read_table(
    path: Path, encoding: str = "utf-8-sig", suffix: str | None = None
) -> tuple[list[str], list[tuple[str, dict]]]:
    """(column names, [(where, row)]) of a csv, jsonl or json (list of records) file."""
    suffix = (suffix or path.suffix).lower()
    if suffix == ".csv":
        return _read_csv(path, encoding)
    if suffix == ".jsonl":
        rows: list[tuple[str, Any]] = list(_read_jsonl(path, encoding))
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding=encoding))
        if not isinstance(data, list):
            raise ValueError("a .json results file must hold a list of rows")
        rows = [(f"row {i}", row) for i, row in enumerate(data, 1)]
    else:
        raise ValueError(f"unsupported results format {suffix!r}; use .csv, .jsonl or .json")
    for where, row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected an object with named fields")
    return list(dict.fromkeys(name for _, row in rows for name in row)), rows


def _fields(names: list[str], columns: dict[str, str], reserved: set[str]) -> dict[str, str]:
    """{field: column}: the explicit mapping, then exact names, then common aliases."""
    if unknown := sorted(set(columns.values()) - set(FIELDS)):
        raise ValueError(f"columns maps to unknown fields {unknown}; use {', '.join(FIELDS)}")
    if absent := sorted(set(columns) - set(names)):
        raise ValueError(f"columns names {absent}, which the file does not have")
    found: dict[str, str] = {}
    for column, field in columns.items():
        if field in found:
            raise ValueError(f"columns {found[field]!r} and {column!r} both map to {field!r}")
        found[field] = column
    free = [n for n in names if n not in columns and n not in reserved]
    aliases = {**_ALIASES, **dict.fromkeys(_OUTPUT, "output"), "tool_calls": "steps"}
    del aliases["answer"]
    for pool in ({field: field for field in FIELDS}, aliases):
        for column in free:
            if (target := pool.get(column)) and column not in found.values():
                if target not in found:
                    found[target] = column
                elif pool is aliases and found[target] in free:
                    raise ValueError(
                        f"columns {found[target]!r} and {column!r} could both be {target!r}; "
                        "name the right one with columns={column: field}"
                    )
    # "answer" is the app's output in most result files, the expected text only otherwise.
    if "answer" in free and "answer" not in found.values():
        field = "output" if "output" not in found else "expected"
        found.setdefault(field, "answer")
    # Only here, not an alias: beside an id or an input, case_id may mean anything else.
    if "case_id" in free and not {"id", "input"} & found.keys():
        found["id"] = "case_id"
    return found


def _score_columns(names: list[str], rows: list, taken: set[str]) -> tuple[list[str], list[str]]:
    """The columns that are clearly scores, and notes on the numeric ones left out."""
    chosen, unclear, notes = [], [], []
    for name in names:
        if name in taken:
            continue
        values = [row.get(name) for _, row in rows]
        given = [v for v in values if not empty(v) and not isinstance(v, bool)]
        numbers = [n for v in given if (n := number(v)) is not None]
        if not numbers:
            if not given and not any(isinstance(v, bool) for v in values):
                notes.append(f"column {name!r} is empty; not used as a score")
            continue
        inside = all(0 <= n <= 1 for n in numbers)
        if _NOT_SCORES.search(name):
            notes.append(f"column {name!r} looks like bookkeeping; not used as a score")
        elif not inside:
            notes.append(f"column {name!r} has values outside 0-1; not used as a score")
        elif len(numbers) < len(given) or _LABEL_NAME.search(name):
            unclear.append(name)
        else:
            chosen.append(name)
    if unclear:
        raise ValueError(
            f"cannot tell whether these columns are scores: {', '.join(map(repr, unclear))} "
            "(mixed text and numbers, or named like human labels); name the score columns with "
            "--score (scores=[...]) and human labels with --label (labels={...})"
        )
    return chosen, notes


def build(
    path: Path,
    names: list[str],
    rows: list[tuple[str, dict]],
    *,
    format: str = "files",
    scores: list[str] | None = None,
    labels: dict[str, str] | None = None,
    columns: dict[str, str] | None = None,
    scale: tuple[float, float] | None = None,
    judge: str | bool | None = None,
    notes: list[str] | None = None,
    judges: dict[str, str | None] | None = None,
    sparse: bool = False,
) -> tuple[Run, dict[str, dict[str, int]]]:
    """A Run and labels per metric and sample id from rows; run.lock["import"] says what was read.

    scores None picks the columns that clearly are scores, [] reads none. judge None marks
    the scores as made by an unknown judge, False as computed without one, text names it.
    judges names them per column (None: code). sparse: a row without a score column was not
    scored, instead of holding an invalid score.
    """
    if not rows:
        raise ValueError("the file has no rows")
    labels, notes = labels or {}, list(notes or [])
    if scale and not scale[0] < scale[1]:
        raise ValueError(f"scale needs low < high, got {scale[0]:g}:{scale[1]:g}")
    wanted = [*(scores or []), *labels.values()]
    if absent := sorted(set(wanted) - set(names)):
        raise ValueError(
            f"the file has no column {', '.join(map(repr, absent))}; it has: {', '.join(names)}"
        )
    found = _fields(names, columns or {}, set(wanted))
    taken = {*found.values(), *labels.values()}
    if scores is None:
        if scale:
            raise ValueError("with a scale, name the score columns with --score (scores=[...])")
        scores, left_out = _score_columns(names, rows, taken)
        notes += left_out
        if not scores:
            raise ValueError(
                f"no column is clearly a score (numbers in 0-1); columns: {', '.join(names)}; "
                "name them with --score (scores=[...]), and --scale for other scales"
            )
        notes.append(f"score columns picked automatically: {', '.join(scores)}")
    used = taken | set(scores)
    extra = [n for n in names if n not in used]
    judge_id = None if judge is False else cast(str, judge or "unknown")
    # A judge the file itself names counts unless the caller says otherwise.
    named: dict[str, str | None] = (judges or {}) if judge is None else {}
    if judge is None and set(scores) - set(named):
        notes.append(
            "scores are treated as coming from an unchecked judge; --no-judge (judge=False) "
            "if code computed them, --judge NAME to name it"
        )
    if "output" not in found:
        notes.append("no output column")
    ids = "column" if "id" in found else "content" if "input" in found else "row"
    if ids == "content" and "case_id" in extra:
        notes.append(
            'case_id was not used; choose it with columns={"case_id": "id"} (--column case_id=id)'
        )
    if ids == "row":
        notes.append("no id or input column: every row is its own case, numbered by position")

    cases: dict[str, TestCase] = {}
    shared: dict[str, dict] = {}  # metadata every row of a case agrees on
    counts: dict[str, int] = {}
    samples, results = [], []
    given: dict[str, dict[str, int]] = {metric: {} for metric in labels}
    for index, (where, row) in enumerate(rows, 1):
        try:
            case_data, sample_data = split_row(row, found)
            metadata = metadata_of(row, found.get("metadata"), extra)
            if ids == "column":
                case_id = row.get(found["id"])
                if missing(case_id):
                    raise ValueError(f"empty id in column {found['id']!r}")
                case_id = text(case_id)
            elif ids == "row":
                case_id = f"row-{index}"
            else:
                same = {k: v for k, v in case_data.items() if k in ("input", "expected")}
                case_id = _content_id(TestCase(id="pending", **same))
            case = TestCase(id=case_id, metadata=metadata, **case_data)
            if first := cases.get(case_id):
                if (first.input, first.expected) != (case.input, case.expected):
                    raise ValueError(
                        f"id {case_id!r} appears with another input or expected; "
                        "only repeats of one case may share an id"
                    )
                shared[case_id] = {
                    k: v for k, v in shared[case_id].items() if k in metadata and metadata[k] == v
                }
            else:
                cases[case_id], shared[case_id] = case, metadata
            run_idx = counts.get(case_id, 0)
            counts[case_id] = run_idx + 1
            sample = Sample(test_case_id=case_id, run_idx=run_idx, metadata=metadata, **sample_data)
            samples.append(sample)
            for column in scores:
                if sparse and column not in row:
                    continue
                value = score(row.get(column), column, where, scale)
                results.append(
                    Score(
                        sample_id=sample.id,
                        metric=column,
                        judge_id=named.get(column, judge_id),
                        value=value,
                        status="invalid" if value is None else "ok",
                        reason="empty or not a number in the file" if value is None else None,
                    )
                )
            for metric, column in labels.items():
                if (found_label := label(row.get(column), column, where)) is not None:
                    given[metric][sample.id] = found_label
        except RecursionError:
            raise ValueError(f"{where}: the value is nested too deeply") from None
        except ValueError as error:
            message = str(error)
            raise ValueError(
                message if message.startswith(where) else f"{where}: {message}"
            ) from None
    for metric, column in labels.items():
        if not given[metric]:
            raise ValueError(f"label column {column!r} is empty")
    for column in scores:
        if all(s.value is None for s in results if s.metric == column):
            raise ValueError(
                f"column {column!r} holds no number (first: {rows[0][1].get(column)!r})"
            )
    if repeated := sum(n > 1 for n in counts.values()):
        notes.append(f"{repeated} case(s) appear more than once; read as repeats")

    final = [c.model_copy(update={"metadata": shared[c.id]}) for c in cases.values()]
    summary = {
        "format": format,
        "file": path.name,
        "columns": found,
        "scores": scores,
        "labels": labels,
        "judge": judge_id,
        "judges": named,
        "sparse": sparse,
        "ids": ids,
        "scale": list(scale) if scale else None,
        "notes": notes,
    }
    seed = json.dumps([dataset_hash(final), sorted(scores)])
    run = Run(
        id=f"import-{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}",
        name=path.stem,
        config_hash=hashlib.sha256(seed.encode()).hexdigest(),
        lock={"import": summary},
        cases=final,
        samples=samples,
        scores=results,
    )
    return run, given

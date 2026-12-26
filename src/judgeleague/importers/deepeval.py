"""Read the test run file that DeepEval writes (test_run_<time>.json); DeepEval is not imported."""

import json
import re
from pathlib import Path
from typing import Any

_DEFAULT_NAME = re.compile(r"test_case_\d+")
# DeepEval's field -> the column that files.build() reads as that field.
_FIELDS = {
    "input": "input",
    "actualOutput": "output",
    "expectedOutput": "expected",
    "retrievalContext": "contexts",
    "context": "reference_contexts",
    "tokenCost": "cost_usd",
}


def _load(path: Path, encoding: str) -> Any:
    return json.loads(path.read_text(encoding=encoding))


def matches(path: Path, encoding: str) -> bool:
    """True for a .json file with DeepEval's list of test cases."""
    if path.suffix.lower() != ".json":
        return False
    try:
        data = _load(path, encoding)
    except ValueError:  # the generic reader says what is wrong
        return False
    return isinstance(data, dict) and "testCases" in data


def _calls(tools: list) -> list[dict]:
    return [
        {
            "name": t["name"],
            "arguments": t.get("inputParameters") or {},
            "result": t.get("output"),
        }
        for t in tools
    ]


def _row(case: dict) -> dict:
    row = {column: case[key] for key, column in _FIELDS.items() if case.get(key) is not None}
    if case.get("toolsCalled") is not None:
        row["steps"] = _calls(case["toolsCalled"])
    if case.get("expectedTools") is not None:
        row["expected_tools"] = [
            {"name": c["name"], "arguments": c["arguments"]} for c in _calls(case["expectedTools"])
        ]
    if case.get("completionTime") is not None:
        row["latency_ms"] = 1000 * case["completionTime"]
    metadata = dict(case.get("metadata") or {})
    if case.get("tags"):
        metadata["tags"] = case["tags"]
    if metadata:
        row["metadata"] = metadata
    return row


def read(
    path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None
) -> tuple[list[str], list[tuple[str, dict]], dict]:
    """(column names, rows, options of files.build) of a test run file."""
    if columns:
        raise ValueError("a DeepEval file has fixed field names: no column mapping")
    data = _load(path, encoding)
    cases = data.get("testCases") if isinstance(data, dict) else None
    if not isinstance(cases, list):
        raise ValueError("not a DeepEval test run: no list of testCases")
    if not cases:
        other = " (conversations are not supported)" if data.get("conversationalTestCases") else ""
        raise ValueError(f"the test run holds no single-turn test cases{other}")
    named = all(
        isinstance(c, dict) and not _DEFAULT_NAME.fullmatch(str(c.get("name"))) for c in cases
    )
    rows, metrics, judges = [], {}, {}
    for number, case in enumerate(cases, 1):
        where = f"test case {number}"
        try:
            row = _row(case)
            if named:
                row["id"] = case["name"]
            values = {}
            for item in case.get("metricsData") or []:
                name = item["name"]
                if name in values:
                    raise ValueError(f"metric {name!r} appears twice; give them distinct names")
                values[name] = None if item.get("error") else item.get("score")
                if item.get("evaluationModel"):
                    judges[name] = item["evaluationModel"]
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{where}: not the expected DeepEval layout: {error!r}") from None
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        metrics.update(dict.fromkeys(values))
        rows.append((where, row | values))
    fields = list(dict.fromkeys(name for _, row in rows for name in row if name not in metrics))
    if clash := [m for m in metrics if any(m in _row(c) or m == "id" for c in cases)]:
        raise ValueError(f"metric names {clash} clash with field names")
    if scores is None and not metrics:
        raise ValueError("the test run holds no metric results")
    names = [*fields, *metrics]
    options = {
        "scores": list(metrics) if scores is None else scores,
        "columns": {},
        "judges": judges,
    }
    return names, rows, options

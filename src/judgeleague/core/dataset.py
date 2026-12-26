"""Load and save test case datasets as jsonl, csv or yaml."""

import ast
import csv
import hashlib
import io
import json
import os
import re
import warnings
from collections.abc import Callable, Iterable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from judgeleague.core.types import Attachment, TestCase

_JSON_FIELDS = ("attachments", "expected_tools", "contexts", "metadata")
_TEXT_FIELDS = ("id", "input", "expected", "group")
# csv cells are text, so the list forms of input and expected get columns of their own.
_CSV_LISTS = {"input_messages": "input", "expected_any": "expected"}
_ALIASES = {
    **dict.fromkeys(("question", "query", "user_input", "prompt"), "input"),
    # "answer" is only a last resort: in Ragas files it is the app's output.
    **dict.fromkeys(("answer", "ground_truth", "reference", "expected_output"), "expected"),
    **dict.fromkeys(("retrieved_contexts", "context"), "contexts"),
}


class _YamlDumper(yaml.SafeDumper):
    pass


def _represent_str(dumper: yaml.SafeDumper, text: str) -> yaml.ScalarNode:
    # PyYAML corrupts U+0085 (next line) unless the string is double-quoted.
    style = '"' if "\x85" in text else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", text, style=style)


_YamlDumper.add_representer(str, _represent_str)


def _locate(path: Path) -> tuple[str, Path]:
    """Return the format suffix and the folder that relative attachment paths start from."""
    suffix = path.suffix.lower()
    if suffix not in (suffixes := (".jsonl", ".csv", ".yaml", ".yml")):
        raise ValueError(f"{path}: unsupported dataset format; use {', '.join(suffixes)}")
    return suffix, Path(os.path.abspath(path.parent))


def _read_jsonl(path: Path, encoding: str) -> Iterator[tuple[str, object]]:
    # Iterating the file (not str.splitlines) keeps U+2028 inside strings intact.
    with path.open(encoding=encoding) as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield f"line {number}", json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"line {number}: {error}") from error


def _read_yaml(path: Path, encoding: str) -> Iterator[tuple[str, object]]:
    try:
        rows = yaml.safe_load(path.read_text(encoding=encoding))
    except yaml.YAMLError as error:
        raise ValueError(str(error)) from error
    if not isinstance(rows, list | None):
        raise ValueError("expected a list of test cases")
    for number, row in enumerate(rows or [], 1):
        yield f"row {number}", row


def _delimiter(text: str) -> str:
    header = re.split("[\r\n]", re.sub('"[^"]*"', "", text), maxsplit=1)[0]
    return max(",;\t", key=header.count)


def _read_csv(path: Path, encoding: str) -> tuple[list[str], list[tuple[str, dict]]]:
    csv.field_size_limit(2**31 - 1)  # the 128 KiB default is too small for long contexts
    with path.open(encoding=encoding, newline="") as file:
        text = file.read()
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=_delimiter(text), strict=True)
    rows = []
    try:
        header = list(reader.fieldnames or [])
        if len(set(header)) != len(header):
            raise ValueError(f"line 1: repeated columns in {header}")
        for cells in reader:
            where = f"line {reader.line_num}"
            if None in cells:
                raise ValueError(f"{where}: more cells than columns")
            if any(cells.values()):  # spreadsheets often leave rows of bare delimiters
                rows.append((where, cells))
    except csv.Error as error:
        raise ValueError(f"line {reader.line_num}: {error}") from error
    return header, rows


def _plan(names: list[str], columns: dict[str, str]) -> dict[str, str | None]:
    """Decide which field each column fills; None sends it to metadata."""
    fields = TestCase.model_fields
    if unknown := [target for target in columns.values() if target not in fields]:
        raise ValueError(f"columns maps to unknown fields {unknown}; use {', '.join(fields)}")
    if names and (absent := [name for name in columns if name not in names]):
        raise ValueError(f"columns mentions {absent}, which the file does not have")
    plan = {name: columns.get(name, name if name in fields else None) for name in names}
    taken = set(plan.values())  # exact names and the explicit mapping win over aliases
    aliases = [n for n in names if not plan[n] and n in _ALIASES and _ALIASES[n] not in taken]
    if any(n != "answer" and _ALIASES[n] == "expected" for n in aliases) and "answer" in aliases:
        aliases.remove("answer")
    plan.update({name: _ALIASES[name] for name in aliases})
    return plan


def _check_clash(names: Iterable[str], plan: dict[str, str | None]) -> None:
    seen: dict[str, str] = {}
    for name in names:
        if target := plan.get(name):
            if target in seen:
                raise ValueError(f"columns {seen[target]!r} and {name!r} both map to {target!r}")
            seen[target] = name


def _as_text(field: str, value: object) -> object:
    # Unquoted numbers are common (id: 1); booleans and dates have no faithful text form.
    if isinstance(value, bool | date):
        raise ValueError(f"{field}: {value!r} was not read as text; put it in quotes")
    if isinstance(value, int | float):
        return str(value)
    if field == "expected" and isinstance(value, list):
        return [_as_text(field, item) for item in value]
    return value


def _contexts(cell: str) -> list:
    # Plain text is one context; pandas writes lists in Python syntax, not JSON.
    for parse in (json.loads, ast.literal_eval):
        try:
            if isinstance(value := parse(cell), list):
                return value
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
    return [cell]


def _fields(row: object, plan: dict, from_csv: bool, moved: dict) -> dict:
    """Turn one file row into TestCase fields."""
    if not isinstance(row, dict):
        raise ValueError("expected a mapping of test case fields")
    if not from_csv:
        _check_clash(row, plan)
    data: dict = {}
    extra: dict = {}
    for name, value in row.items():
        target = plan.get(name)
        if from_csv:
            # An empty cell means "not set", except that input may be empty text.
            if value is None or (not value and target != "input"):
                continue
            target = _CSV_LISTS.get(name, target)
            if target == "contexts":
                value = _contexts(value)
            elif name in _CSV_LISTS or target in _JSON_FIELDS:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError as error:
                    raise ValueError(f"column {name!r} must hold JSON: {error}") from error
        if target is None:
            if isinstance(value, date):
                raise ValueError(f"{name}: {value!r} was not read as text; put it in quotes")
            extra[name] = value
        elif data.get(target, "") == "":
            data[target] = value
        elif value != "":
            raise ValueError(f"{target!r} is set by two columns")
    for field in _TEXT_FIELDS:
        if field in data:
            data[field] = _as_text(field, data[field])
    if extra:
        metadata = data.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a mapping")
        if clash := sorted(set(extra) & set(metadata)):
            raise ValueError(f"columns {clash} clash with keys already in metadata")
        data["metadata"] = {**metadata, **extra}
        moved.update(dict.fromkeys(extra))
    return data


def _dump(case: TestCase, **options) -> dict:
    # Defaults are left out so that adding a model field later does not change existing ids.
    row = case.model_dump(mode="json", exclude_defaults=True, **options)
    if isinstance(case.input, list):  # message parts need their defaulted "type" kept
        row["input"] = [message.model_dump(mode="json") for message in case.input]
    return row


def _content_id(case: TestCase) -> str:
    encoded = json.dumps(_dump(case, exclude={"id"}), sort_keys=True, ensure_ascii=False).encode()
    return f"tc-{hashlib.sha256(encoded).hexdigest()[:16]}"


def _map_uris(case: TestCase, change: Callable[[str], str]) -> TestCase:
    """Apply change to the path of every local attachment, including those in messages."""

    def move(item: Attachment) -> Attachment:
        return item if item.is_remote else item.model_copy(update={"uri": change(item.uri)})

    def move_part(part):
        if part.type == "text":
            return part
        return part.model_copy(update={"attachment": move(part.attachment)})

    def move_message(message):
        if isinstance(message.content, str):
            return message
        return message.model_copy(update={"content": [move_part(p) for p in message.content]})

    update: dict = {"attachments": [move(item) for item in case.attachments]}
    if isinstance(case.input, list):
        update["input"] = [move_message(message) for message in case.input]
    return case.model_copy(update=update)


def load_dataset(
    path: str | Path, columns: dict[str, str] | None = None, encoding: str = "utf-8-sig"
) -> list[TestCase]:
    """Read test cases; a missing id is derived from the case content.

    columns maps file columns to fields; common names such as "question" are recognised,
    other columns go to metadata. Attachment paths are relative to the dataset's folder.
    """
    path = Path(path)
    suffix, folder = _locate(path)
    cases: dict[str, TestCase] = {}
    moved: dict[str, None] = {}
    try:
        header = None
        rows: list[tuple[str, Any]]
        if suffix == ".csv":
            header, rows = _read_csv(path, encoding)
            names = header
        else:
            reader = _read_jsonl if suffix == ".jsonl" else _read_yaml
            rows = list(reader(path, encoding))
            names = list(dict.fromkeys(k for _, row in rows if isinstance(row, dict) for k in row))
            if not all(isinstance(name, str) for name in names):
                raise ValueError(f"field names must be text: {names}")
        plan = _plan(names, columns or {})
        if header is not None:
            _check_clash(header, plan)
        for where, row in rows:
            try:
                data = _fields(row, plan, header is not None, moved)
                derive = data.get("id") in (None, "")
                case = TestCase.model_validate({**data, "id": "pending"} if derive else data)
                if derive:
                    case = case.model_copy(update={"id": _content_id(case)})
                if case.id in cases:
                    raise ValueError(f"duplicate id {case.id!r}")
            except ValueError as error:
                raise ValueError(f"{where}: {error}") from error
            cases[case.id] = _map_uris(case, lambda uri: (folder / uri).as_posix())
    except UnicodeError as error:
        hint = 'pass the file\'s encoding, e.g. encoding="cp1254" for Turkish spreadsheet exports'
        raise ValueError(f"{path}: cannot decode as {encoding!r}; {hint}") from error
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if moved:
        warnings.warn(f"{path}: columns moved to metadata: {', '.join(moved)}", stacklevel=2)
    return list(cases.values())


def _to_csv(rows: list[dict]) -> str:
    column = {field: name for name, field in _CSV_LISTS.items()}
    table = [
        {column[k] if k in column and isinstance(v, list) else k: v for k, v in row.items()}
        for row in rows
    ]
    lists = [name for name in _CSV_LISTS if any(name in row for row in table)]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[*TestCase.model_fields, *lists])
    writer.writeheader()
    as_json = {*_JSON_FIELDS, *_CSV_LISTS}
    for row in table:
        cells = {k: json.dumps(v, ensure_ascii=False) for k, v in row.items() if k in as_json}
        writer.writerow({**row, **cells})
    return buffer.getvalue()


def save_dataset(cases: Iterable[TestCase], path: str | Path) -> None:
    """Write test cases in the format given by the file suffix.

    Attachments under the target folder are stored as relative paths. One csv limit: an
    empty cell means "not set", so expected="" and group="" are read back as None.
    """
    path = Path(path)
    suffix, folder = _locate(path)

    def portable(uri: str) -> str:
        full = Path(os.path.abspath(uri))  # in memory, relative means relative to the cwd
        return (full.relative_to(folder) if full.is_relative_to(folder) else full).as_posix()

    rows = [_dump(_map_uris(case, portable)) for case in cases]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: test case ids must be unique")
    if suffix == ".jsonl":
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    elif suffix == ".csv":
        text = _to_csv(rows)
    else:
        text = yaml.dump(rows, Dumper=_YamlDumper, allow_unicode=True, sort_keys=False)
    path.write_bytes(text.encode("utf-8"))

"""Human labels: checks, agreement with the judge, and the file a person fills in."""

import csv
import os
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Literal, cast

import numpy as np

from judgeleague.core.runner import _input_files
from judgeleague.core.types import Attachment, Run, Sample, TestCase
from judgeleague.trust.agreement import Agreement, agreement
from judgeleague.trust.collect import ScoredCase, collect_scores

LABEL_COLUMNS = ("id", "input", "output", "expected", "label")
_FORMULA = ("=", "+", "-", "@", "\t", "\r")  # a spreadsheet would run such a cell
LabelFile = tuple[str, str, Attachment, str | None]  # side, path or URL, record, what is wrong
FileCheck = Callable[[Attachment], str | None]  # what is wrong with a local file, or None


def check_labels(
    metric: str, given: Mapping[str, int], scale: str | None, owners: Mapping[str, str], cases
) -> tuple[str, list[tuple[str, str | None, int]]]:
    """(scale, [(case id, sample id or None, label)]); owners maps sample ids to case ids."""
    if unknown := sorted(str(k) for k in given if k not in owners and k not in cases):
        raise ValueError(f"labels of metric {metric!r} name unknown case or sample ids: {unknown}")
    bad = sorted(k for k, v in given.items() if v not in (0, 1, 2, 3, 4, 5))
    if bad:
        raise ValueError(f"labels of metric {metric!r} must be 0/1 or 1-5, check ids: {bad}")
    if scale is None:
        scale = "ordinal" if any(v > 1 for v in given.values()) else "binary"
    if scale not in ("binary", "ordinal"):
        raise ValueError(f"scale of metric {metric!r} must be 'binary' or 'ordinal', got {scale!r}")
    allowed = (0, 1) if scale == "binary" else (1, 2, 3, 4, 5)
    if bad := sorted(k for k, v in given.items() if v not in allowed):
        raise ValueError(f"labels of metric {metric!r} are not {scale}, check ids: {bad}")
    items: list[tuple[str, str | None, int]] = [
        (owners[k], k, int(v)) if k in owners else (k, None, int(v)) for k, v in given.items()
    ]
    whole = {case for case, sample, _ in items if sample is None}
    if twice := sorted(whole & {case for case, sample, _ in items if sample is not None}):
        raise ValueError(f"metric {metric!r}: cases labelled both as case and by sample: {twice}")
    return scale, items


def judged_value(case: ScoredCase, sample_id: str | None) -> float | None:
    """The judge score a label is about: of one sample, or the mean of the case."""
    if sample_id is None:
        return sum(case.values) / len(case.values) if case.values else None
    return next((s.value for s in case.samples if s.id == sample_id), None)


def on_scale(value: float, scale: str, threshold: float) -> int:
    """A judge score in 0-1 as a label of the human scale; threshold is the score to pass."""
    return int(value >= threshold) if scale == "binary" else round(1 + 4 * value)


def agreement_over(
    scale: str, items: list, cases: Mapping[str, ScoredCase], threshold: float, alpha: float = 0.05
) -> tuple[Agreement, int]:
    """Agreement over the labelled items that have a judge score, and how many have none."""
    judge, human, keys, unscored = [], [], [], 0
    for case_id, sample_id, label in items:
        case = cases[case_id]
        value = judged_value(case, sample_id)
        if value is None:
            unscored += 1
            continue
        judge.append(on_scale(value, scale, threshold))
        human.append(label)
        keys.append(f"g:{case.group}" if case.group is not None else f"c:{case_id}")
    known = cast(Literal["binary", "ordinal"], scale)  # check_labels() allows only these
    return agreement(judge, human, known, keys, alpha), unscored


def _shown(value: str | list | None) -> str:
    """Input or expected of a case as one readable cell."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if all(isinstance(item, str) for item in value):
        return " | ".join(value)
    lines = []
    for message in value:
        content = message.content
        if not isinstance(content, str):
            content = " ".join(p.text if p.type == "text" else f"[{p.type}]" for p in content)
        lines.append(f"{message.role}: {content}")
    return "\n".join(lines)


def _candidates(run: Run, metric: str | None) -> dict[str, list[Sample]]:
    """{case id: samples a person can label}: those with a judge score (of `metric`)."""
    data = collect_scores(run) if run.scores else {}
    if metric is not None and metric not in data:
        raise ValueError(f"the run has no metric {metric!r}; it has: {', '.join(data) or 'none'}")
    if data:
        chosen = [data[metric]] if metric else data.values()
        samples = (s for cases in chosen for c in cases.values() for s in c.samples)
        scored = {s.id for s in samples if s.value is not None}
    else:
        scored = {s.id for s in run.samples if s.error is None}
    found: dict[str, list[Sample]] = {}
    for sample in sorted(run.samples, key=lambda s: (s.test_case_id, s.run_idx)):
        if sample.id in scored:
            found.setdefault(sample.test_case_id, []).append(sample)
    return found


def _files(case: TestCase | None, sample: Sample, check: FileCheck | None) -> list[LabelFile]:
    """The input files of a case, then the output files of a sample, each once per side."""
    given = _input_files(case) if case else []
    made = [*sample.attachments, *(a for step in sample.steps or () for a in step.attachments)]
    found: dict[tuple[str, str], tuple[str, list[Attachment]]] = {}
    for side, items in (("input", given), ("output", made)):
        for item in items:
            address = item.uri if item.is_remote else os.path.abspath(item.uri)
            key = address if item.is_remote else os.path.normcase(address)
            found.setdefault((side, key), (address, []))[1].append(item)
    result = []
    for (side, _), (address, records) in found.items():
        problem = None  # records of one file may hold different digests: check them all
        if check and not records[0].is_remote:
            problem = next(filter(None, map(check, records)), None)
        result.append((side, address, records[0], problem))
    return result


def _line(file: LabelFile) -> str:
    side, address, _, problem = file
    text = f"{side}: {' '.join(address.splitlines())}"
    return f"{text} ({problem})" if problem else text


def sample_for_labeling(run: Run, n: int, seed: int = 0, metric: str | None = None) -> list[dict]:
    """Up to n cases drawn at random, one output each, as rows for write_labels_file().

    The same seed gives the same order, so a larger n only adds rows. Judge scores are left
    out so that they cannot influence the person who labels. "files" names the input and
    output files, one per line; whether they are still on disk is not checked here.
    """
    return [row for row, _ in draw_for_labeling(run, n, seed, metric)]


def draw_for_labeling(
    run: Run, n: int, seed: int = 0, metric: str | None = None, check: FileCheck | None = None
) -> list[tuple[dict, list[LabelFile]]]:
    """The rows of sample_for_labeling(), each with its files; `check` looks at the local ones."""
    if n < 1:
        raise ValueError("n must be at least 1")
    found = _candidates(run, metric)
    if not found:
        raise ValueError("the run has no scored output to label")
    cases: dict[str, TestCase] = {c.id: c for c in run.cases}
    total = Counter(s.test_case_id for s in run.samples)
    ids = list(found)
    rng = np.random.default_rng(seed)
    rows = []
    for position in rng.permutation(len(ids))[:n]:
        case_id = ids[position]
        sample = found[case_id][rng.integers(len(found[case_id]))]
        case = cases.get(case_id)
        files = _files(case, sample, check)
        row = {
            "id": case_id if total[case_id] == 1 else sample.id,
            "input": _shown(case.input) if case else "",
            "output": sample.output,
            "expected": _shown(case.expected) if case else "",
            "files": "\n".join(map(_line, files)),
        }
        rows.append((row, files))
    return rows


def _escape(text: str) -> str:
    return "'" + text if text.lstrip("'").startswith(_FORMULA) else text


def _unescape(text: str) -> str:
    return text[1:] if text.startswith("'") and text.lstrip("'").startswith(_FORMULA) else text


def write_labels_file(
    rows: Iterable[Mapping], path: str | Path, overwrite: bool = False, delimiter: str = ","
) -> Path:
    """A CSV with an empty label column for a person; an existing file is not replaced.

    A "files" column is added when a row has files. Spreadsheets in many countries expect
    delimiter ";"; read_labels() detects it.
    """
    if delimiter not in (",", ";", "\t"):
        raise ValueError(f"delimiter must be ',', ';' or a tab, not {delimiter!r}")
    path = Path(path)
    if path.exists() and not overwrite:
        raise ValueError(f"{path} already exists and may hold labels; choose another name")
    rows = list(rows)
    names = list(LABEL_COLUMNS[:-1])
    if any(row.get("files") for row in rows):
        names.append("files")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=delimiter)
        writer.writerow([*names, LABEL_COLUMNS[-1]])
        for row in rows:
            writer.writerow(
                [*(_escape(str(row.get(n) or "" if n == "files" else row[n])) for n in names), ""]
            )
    return path


def read_labels(
    path: str | Path, run: Run | None = None, encoding: str = "utf-8-sig"
) -> dict[str, int]:
    """{case or sample id: label} of a filled labels file; rows without a label are left out.

    With `run`, warns when the file shows other outputs than the run holds.
    """
    from judgeleague.importers.files import read_table
    from judgeleague.importers.values import label

    path = Path(path)
    try:
        names, rows = read_table(path, encoding)
    except UnicodeError as error:
        raise ValueError(f"{path}: not UTF-8; save it as CSV UTF-8") from error
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if absent := [n for n in ("id", "label") if n not in names]:
        raise ValueError(f"{path}: no column {', '.join(absent)}; it has: {', '.join(names)}")
    outputs = {}
    if run is not None:
        for sample in run.samples:
            outputs[sample.id] = sample.output
        # A label by case id is comparable only when the case has one output.
        counts = Counter(s.test_case_id for s in run.samples)
        for sample in run.samples:
            if counts[sample.test_case_id] == 1:
                outputs[sample.test_case_id] = sample.output
    result: dict[str, int] = {}
    blank = skipped = changed = 0
    for where, row in rows:
        key = _unescape(str(row.get("id") or ""))
        value = label(row.get("label"), "label", f"{path}: {where}")
        if value is None:
            blank += 1
            continue
        if not key or key in result:
            raise ValueError(f"{path}: {where}: the id is empty or appears twice: {key!r}")
        result[key] = value
        skipped, blank = skipped + blank, 0
        shown = row.get("output")
        if key in outputs and isinstance(shown, str) and len(outputs[key]) < 30_000:
            changed += _unescape(shown).split() != outputs[key].split()
    if not result:
        raise ValueError(f"{path}: no row has a label")
    if skipped:
        warnings.warn(
            f"{skipped} row(s) without a label sit above labelled ones; labels are a random "
            "sample only if you label from the top without skipping",
            stacklevel=2,
        )
    if changed:
        warnings.warn(
            f"{changed} labelled row(s) show another output than this run has; were the labels "
            "made for another run?",
            stacklevel=2,
        )
    return result

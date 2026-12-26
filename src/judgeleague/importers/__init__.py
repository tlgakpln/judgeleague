"""load_results(): read the result file of any tool as a Run and human labels."""

from pathlib import Path

from judgeleague.core.types import Run
from judgeleague.importers import deepeval, files, langfuse, phoenix, ragas

FORMATS = ("auto", "csv", "jsonl", "json", "ragas", "deepeval", "langfuse", "phoenix")
_OWN = {"deepeval": deepeval, "langfuse": langfuse, "phoenix": phoenix}  # files with a layout
__all__ = ["load_results"]


def load_results(
    path: str | Path,
    *,
    format: str = "auto",
    scores: list[str] | None = None,
    labels: dict[str, str] | None = None,
    columns: dict[str, str] | None = None,
    encoding: str = "utf-8-sig",
    scale: tuple[float, float] | None = None,
    judge: str | bool | None = None,
) -> tuple[Run, dict[str, dict[str, int]]]:
    """(run, labels) of a results file, ready for trust_report(run, labels) and compare().

    format "auto" recognises Ragas, DeepEval, Langfuse and Phoenix files, else reads by the
    suffix. scores names the score columns; None takes the numeric columns within 0-1, [] reads
    none. In Langfuse and Phoenix one trace is one sample, the names are those of its scores,
    and human annotations of the same name are returned as labels. labels maps a
    metric to the column of its human labels, columns maps a column to a field (files.FIELDS).
    scale=(low, high) maps scores onto 0-1. judge: None treats the scores as made by an
    unchecked judge, False as computed by code, text names the judge. run.lock["import"]
    records what was read as what. Nothing from the file is executed.
    """
    path = Path(path)
    if format not in FORMATS:
        raise ValueError(f"unknown format {format!r}; use {', '.join(FORMATS)}")
    try:
        if path.stat().st_size > files.MAX_BYTES:
            limit = files.MAX_BYTES // 1_000_000
            raise ValueError(f"the file is larger than {limit} MB; split it")
        found = format if format in _OWN else None
        if format == "auto":
            found = next((k for k, m in _OWN.items() if m.matches(path, encoding)), None)
        if found:
            names, rows, options = _OWN[found].read(path, encoding, scores, columns)
            labels = {**options.pop("labels", {}), **(labels or {})}
        else:
            reader = path if format in ("auto", "ragas") else path.with_suffix(f".{format}")
            names, rows = files.read_table(path, encoding, reader.suffix)
            found, options = "files", {"scores": scores, "columns": columns}
            if format == "ragas" or (format == "auto" and ragas.matches(names)):
                found = "ragas"
        return files.build(
            path, names, rows, format=found, labels=labels, scale=scale, judge=judge, **options
        )
    except UnicodeError as error:
        raise ValueError(
            f'{path}: cannot decode as {encoding!r}; pass the file\'s encoding, e.g. "cp1254"'
        ) from error
    except RecursionError:
        raise ValueError(f"{path}: the file is nested too deeply") from None
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error

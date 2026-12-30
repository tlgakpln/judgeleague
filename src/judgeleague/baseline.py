"""Baselines: a small committable file of scores, and finding the run a reference names."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

from judgeleague.core.dataset import _map_uris
from judgeleague.core.lockfile import _content
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.metrics.requirements import QUESTIONS, exam
from judgeleague.store import Store
from judgeleague.trust.collect import collect_scores

DEFAULT_BASELINE = "judgeleague.baseline.json"
BASELINE_VERSION = 1
_FORMAT = "judgeleague.baseline"
_FILES = "judgeleague_files"  # what files_of() says, if it is known
_NO_FILES = "none"
_HASHED = "judgeleague_hashed"  # case metadata key: input and expected are hashes


def _hash(value: object) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _fingerprint(case: TestCase) -> TestCase:
    if _HASHED in case.metadata:
        return case
    data = _map_uris(case, _content).model_dump(mode="json")
    files = files_of(case)
    expected = None if data["expected"] is None else _hash(data["expected"])
    return TestCase(
        id=case.id,
        input=_hash(data["input"]),
        expected=expected,
        group=case.group,
        metadata={_HASHED: True, **_questions(case), **({_FILES: files} if files else {})},
    )


def files_of(case: TestCase) -> str | None:
    """What the attachments of a case hold, as one text; None if that is not known."""
    if _HASHED in case.metadata:
        return cast(str | None, case.metadata.get(_FILES))
    found = []
    for file in case.attachments:
        digest = f"sha256:{file.sha256.lower()}" if file.sha256 else file.uri
        if not file.sha256 and not file.is_remote:
            digest = _content(file.uri)
            if not digest.startswith("sha256:"):
                return None
        found.append([digest, file.at])
    return _hash(found) if found else _NO_FILES


def _questions(case: TestCase) -> dict[str, str]:
    """The hashed questions of the requirements metric: other questions are another exam."""
    return {QUESTIONS: _hash(exam(case))} if QUESTIONS in case.metadata else {}


def from_file(run: Run) -> bool:
    """Whether the run was read from a baseline file, which holds hashes instead of inputs."""
    return any(_HASHED in case.metadata for case in run.cases)


def comparable(baseline: Run, candidate: Run) -> tuple[Run, Run]:
    """Both runs in a form compare() can check: if one is a baseline file, both are hashed."""
    runs = (baseline, candidate)
    if not any(_HASHED in case.metadata for run in runs for case in run.cases):
        return runs
    hashed = tuple(
        run.model_copy(update={"cases": [_fingerprint(c) for c in run.cases]}) for run in runs
    )
    return cast(tuple[Run, Run], hashed)


def save_baseline(run: Run, path: str | Path = DEFAULT_BASELINE) -> Path:
    """Write scores, input hashes and the lock of a finished run; no inputs, outputs or reasons.

    It does not check whether the scores are valid: the caller decides.
    """
    path = Path(path)
    if not run.complete:
        raise ValueError(f"run {run.id} is unfinished and cannot be a baseline")
    if not run.cases:
        raise ValueError(f"run {run.id} has no stored cases and cannot be a baseline")
    if path.exists():
        load_baseline(path)  # never overwrite a file that is something else
    data = collect_scores(run)
    own: dict[str, list] = {}
    for sample in run.samples:
        own.setdefault(sample.test_case_id, []).append(sample)
    rows = []
    for case in sorted(run.cases, key=lambda c: c.id):
        hashed = _fingerprint(case)
        samples = {
            s.id: {"run": s.run_idx, "error": s.error is not None, "scores": {}}
            for s in own.get(case.id, [])
        }
        for metric, cases in data.items():
            for scored in cases[case.id].samples:
                samples[scored.id]["scores"][metric] = scored.slots
        row: dict[str, Any] = {"id": case.id, "input": hashed.input, "expected": hashed.expected}
        if case.group is not None:
            row["group"] = case.group
        files = files_of(hashed)
        if files != _NO_FILES:
            row["attachments"] = files
        if QUESTIONS in hashed.metadata:
            row[QUESTIONS] = hashed.metadata[QUESTIONS]
        row["samples"] = sorted(samples.values(), key=lambda s: s["run"])
        rows.append(row)
    head = {
        "format": _FORMAT,
        "version": BASELINE_VERSION,
        "run_id": run.id,
        "created_at": run.created_at.isoformat(),
        "name": run.name,
        "config_hash": run.config_hash,
        "judges": {s.metric: s.judge_id for s in run.scores},
        "lock": run.lock,
        "attachments": True,  # a case without them has none; older files do not say
    }
    # One case per line keeps diffs readable.
    top = json.dumps(head, indent=2, sort_keys=True, allow_nan=False)[:-2]
    lines = ",\n".join("    " + json.dumps(row, allow_nan=False) for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f'{top},\n  "cases": [\n{lines}\n  ]\n}}\n'.encode())
    return path


def load_baseline(path: str | Path) -> Run:
    """Read a baseline file as a Run without outputs; see comparable() before compare()."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data["format"] != _FORMAT:
            raise KeyError("format")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path} is not a judgeleague baseline file") from error
    if data.get("version") != BASELINE_VERSION:
        raise ValueError(
            f"{path}: unknown baseline version {data.get('version')!r}; this judgeleague reads "
            f"version {BASELINE_VERSION}"
        )
    try:
        cases, samples, scores = [], [], []
        silent = _NO_FILES if data.get("attachments") else None
        for row in data["cases"]:
            files = row.get("attachments", silent)
            cases.append(
                TestCase(
                    id=row["id"],
                    input=row["input"],
                    expected=row["expected"],
                    group=row.get("group"),
                    metadata={_HASHED: True}
                    | ({_FILES: files} if files else {})
                    | ({QUESTIONS: row[QUESTIONS]} if QUESTIONS in row else {}),
                )
            )
            for item in row["samples"]:
                sample = Sample(
                    test_case_id=row["id"],
                    run_idx=item["run"],
                    output="",
                    error="app call failed" if item["error"] else None,
                )
                samples.append(sample)
                for metric, values in item["scores"].items():
                    scores += [
                        Score(
                            sample_id=sample.id,
                            metric=metric,
                            repeat=i,
                            value=value,
                            status="invalid" if value is None else "ok",
                            judge_id=data["judges"][metric],
                        )
                        for i, value in enumerate(values)
                    ]
        return Run(
            id=data["run_id"],
            created_at=data["created_at"],
            name=data["name"],
            config_hash=data["config_hash"],
            lock=data["lock"],
            cases=cases,
            samples=samples,
            scores=scores,
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"{path}: damaged baseline file ({type(error).__name__})") from error


def resolve_run(ref: str, store_path: str | Path) -> Run:
    """The run named by an id, id prefix, run name, last, last~N or a baseline file path."""
    path = Path(ref)
    last = re.fullmatch(r"last(?:~(\d+))?", ref)
    if not last and path.is_file() and (path.suffix == ".json" or len(path.parts) > 1):
        return load_baseline(path)
    if Path(store_path).is_file():
        store = Store(store_path)
        runs = store.list_runs()
        finished = [r for r in runs if r.complete]
        if last:
            back = int(last[1] or 0)
            if back >= len(finished):
                raise ValueError(f"no run {ref!r}: {len(finished)} finished run(s) are stored")
            return store.get_run(finished[back].id)
        for found in ([r for r in runs if r.id == ref], [r for r in finished if r.name == ref]):
            if found:
                return store.get_run(found[0].id)
        ids = [r.id for r in runs if r.id.startswith(ref)]
        if len(ids) > 1:
            raise ValueError(f"{ref!r} matches several runs: {', '.join(ids[:5])}")
        if ids:
            return store.get_run(ids[0])
    if path.is_file():
        return load_baseline(path)
    if last and not Path(store_path).is_file():
        hint = "run `judgeleague run` first, or name a baseline file"
        raise ValueError(f"no runs are stored yet in {store_path}; {hint}")
    raise ValueError(f"there is no run or baseline file {ref!r} (runs are read from {store_path})")

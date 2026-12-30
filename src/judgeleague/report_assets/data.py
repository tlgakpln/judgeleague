"""The case list of the HTML report as plain data for its script."""

import json
import re
from collections.abc import Callable, Mapping

from judgeleague.baseline import _HASHED
from judgeleague.comparison import input_start
from judgeleague.core.report_types import RunComparison
from judgeleague.core.types import Attachment, Run, Sample, Score, TestCase
from judgeleague.report_assets.text import visible
from judgeleague.trust.collect import collect_scores, kinds_of, thresholds_for

_PREVIEW = 160
Media = Callable[[Attachment], str | None]


def has_content(run: Run) -> bool:
    """False for a run read from a baseline file: it holds hashes, no inputs or outputs."""
    return not run.cases or any(case.metadata != {_HASHED: True} for case in run.cases)


def _plain(value: object) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return visible(value)


def _file(item: Attachment) -> str:
    """Kind, type and name; never the content, the folder or the query of a URL."""
    if item.uri.lower().startswith("data:"):
        name = "embedded data"
    else:
        uri = re.split(r"[?#]", item.uri)[0] if item.is_remote else item.uri
        name = re.split(r"[/\\]", uri.rstrip("/\\"))[-1]
    return visible(f"{item.kind}: {name} ({item.mime})")


def _shown(item: Attachment, media: Media | None) -> str | list[str]:
    """The name of a file, or [name, kind, address] if the page may show or play it."""
    url = media(item) if media else None
    return [_file(item), item.kind, url] if url else _file(item)


def _input(case: TestCase, media: Media | None) -> list[list]:
    if isinstance(case.input, str):
        return [["", visible(case.input), []]]
    result = []
    for message in case.input:
        text = message.content
        files: list[str | list[str]] = []
        if isinstance(text, list):
            files = [_shown(p.attachment, media) for p in text if hasattr(p, "attachment")]
            text = "\n".join(getattr(p, "text", "") for p in text)
        result.append([message.role, visible(text), files])
    return result


def preview(case: TestCase | None) -> str:
    """The beginning of the input on one line."""
    return visible(input_start(case, _PREVIEW))


def _sample(sample: Sample, scores: list[Score], content: bool, media: Media | None) -> dict:
    result: dict[str, object] = {
        "n": sample.run_idx + 1,
        "lat": sample.latency_ms,
        "cost": sample.cost_usd,
        "sc": [
            [visible(s.metric), s.repeat + 1, s.value]
            + ([visible(s.reason or ""), s.raw, visible(s.unit or "")] if content else [])
            for s in sorted(scores, key=lambda s: (s.metric, s.repeat))
        ],
    }
    if sample.error is not None:
        result["err"] = visible(sample.error) if content else "app call failed"
    if not content:
        return result
    result["out"] = visible(sample.output)
    result["att"] = [_shown(a, media) for a in sample.attachments]
    if sample.retrieved_contexts is not None:
        result["ctx"] = [visible(c) for c in sample.retrieved_contexts]
    if sample.steps is not None:
        result["steps"] = [
            {
                "head": visible(" ".join(filter(None, [s.kind, s.name]))),
                "body": "" if s.content is None else _plain(s.content),
                "t": s.t_ms,
                "att": [_shown(a, media) for a in s.attachments],
            }
            for s in sample.steps
        ]
    if sample.metadata:
        result["meta"] = _plain(sample.metadata)
    return result


def _case(case: TestCase, media: Media | None) -> dict:
    expected = [case.expected] if isinstance(case.expected, str) else case.expected or []
    result: dict[str, object] = {
        "in": _input(case, media),
        "exp": [visible(e) for e in expected],
        "att": [_shown(a, media) for a in case.attachments],
        "grp": visible(case.group or ""),
    }
    if case.contexts is not None:
        result["ctx"] = [visible(c) for c in case.contexts]
    if case.expected_tools is not None:
        result["tools"] = _plain([t.model_dump(mode="json") for t in case.expected_tools])
    if case.metadata:
        result["meta"] = _plain(case.metadata)
    return result


def _samples(run: Run) -> tuple[dict[str, list[Sample]], dict[str, list[Score]]]:
    by_case: dict[str, list[Sample]] = {case.id: [] for case in run.cases}
    by_sample: dict[str, list[Score]] = {}
    for sample in sorted(run.samples, key=lambda s: s.run_idx):
        by_case.setdefault(sample.test_case_id, []).append(sample)
    for score in run.scores:
        by_sample.setdefault(score.sample_id, []).append(score)
    return by_case, by_sample


def _changes(comparison: RunComparison | None) -> tuple[set[str], set[str], dict[str, float]]:
    worse: set[str] = set()
    better: set[str] = set()
    delta: dict[str, float] = {}
    for m in comparison.metrics if comparison else []:
        worse.update(c.case_id for c in m.regressed)
        worse.update(m.new_violations or [])
        better.update(c.case_id for c in m.improved)
        for c in [*m.regressed, *m.improved, *m.unchanged]:
            if c.mean_before is None or c.mean_after is None:
                continue
            change = c.mean_after - c.mean_before
            if abs(change) > abs(delta.get(c.case_id, 0.0)) or c.case_id not in delta:
                delta[c.case_id] = change
    return worse, better, delta


def case_data(
    run: Run,
    baseline: Run | None,
    comparison: RunComparison | None,
    pass_threshold: float | Mapping[str, float] | None,
    content: bool,
    media: Media | None = None,
) -> list[dict]:
    """One dict per case of the run: flags, largest change and every repeat."""
    scored = collect_scores(run)
    thresholds = thresholds_for(scored, pass_threshold, kinds_of(run, baseline)) if scored else {}
    cases = {case.id: case for case in run.cases}
    own, scores = _samples(run)
    before, before_scores = _samples(baseline) if baseline else ({}, {})
    keep = content and baseline is not None and has_content(baseline)
    worse, better, delta = _changes(comparison)
    stored = content and has_content(run)
    result = []
    for case_id, samples in own.items():
        entries = {m: scored[m][case_id] for m in scored if case_id in scored[m]}
        flags = {
            "worse": case_id in worse,
            "better": case_id in better,
            "failed": any(v < thresholds[m] for m, c in entries.items() for v in c.values),
            "invalid": any(v is None for c in entries.values() for v in c.slots),
            "error": any(s.error is not None for s in samples),
        }
        item = {
            "id": visible(case_id),
            "f": [name for name, on in flags.items() if on],
            "d": delta.get(case_id),
            "runs": [_sample(s, scores.get(s.id, []), stored, media) for s in samples],
        }
        if baseline:
            old = before.get(case_id, [])
            item["base"] = [_sample(s, before_scores.get(s.id, []), keep, media) for s in old]
        if stored and case_id in cases:
            item |= _case(cases[case_id], media) | {"p": preview(cases[case_id])}
        result.append(item)
    return result

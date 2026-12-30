"""Scores of a run arranged by metric and case, and per-case pass rates."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from judgeleague.core.report_types import PassRate
from judgeleague.core.types import Run, Sample

PASS_THRESHOLD = 0.5
_MAX_INVALID = 0.1  # above this share of invalid scores a metric is not measured
# The score is the share of supported statements, and one unsupported statement is an error.
# On RAGTruth a pass mark of 0.5 let 69 of 75 wrong answers through (docs/metrics.md).
_KIND_THRESHOLDS = {
    "requirements": 1.0,  # each question is a requirement; at 0.5 half may be missed
    "faithfulness": 1.0,
    "image_faithfulness": 1.0,
    "audio_faithfulness": 1.0,
    "image_text": 1.0,
    "speech_accuracy": 1.0,  # a lost "not" is one word of many
}


@dataclass
class ScoredSample:
    """One app run seen by one metric: a slot per metric repeat, None if invalid or missing."""

    id: str
    slots: list[float | None]
    error: bool

    @property
    def value(self) -> float | None:
        """Mean of the valid repeats; None if there is none."""
        valid = [v for v in self.slots if v is not None]
        return sum(valid) / len(valid) if valid else None


@dataclass
class ScoredCase:
    """One test case seen by one metric."""

    id: str
    group: str | None
    samples: list[ScoredSample]
    repeats: int  # 0 for imported traces, where a case without a score has nothing missing
    # Imported traces the metric never scored: whether each had an app error.
    unscored: list[bool] = field(default_factory=list)

    @property
    def slots(self) -> list[float | None]:
        """All score slots; a case that was never run counts as one missing sample."""
        return [v for s in self.samples for v in s.slots] or [None] * self.repeats

    @property
    def values(self) -> list[float]:
        """One value per sample that has a valid score."""
        return [s.value for s in self.samples if s.value is not None]

    def filled(self, value: float) -> list[float]:
        """One value per sample with every invalid or missing score taken as `value`."""
        runs = [s.slots for s in self.samples] or ([self.slots] if self.slots else [])
        return [float(np.mean([value if v is None else v for v in run])) for run in runs]


def collect_scores(run: Run) -> dict[str, dict[str, ScoredCase]]:
    """{metric: {case_id: scores}}; every metric lists every case of the run.

    In imported traces (lock["import"]["sparse"]) a sample without a score record was never
    scored: it is listed as unscored, not as a missing score.
    """
    sparse = run.lock.get("import", {}).get("sparse", False)
    recorded = {(score.metric, score.sample_id) for score in run.scores}
    scores: dict[tuple[str, str, int], float | None] = {}
    repeats: dict[str, set[int]] = {}
    for score in run.scores:
        scores[score.metric, score.sample_id, score.repeat] = score.value
        repeats.setdefault(score.metric, set()).add(score.repeat)
    samples: dict[str, list[Sample]] = {case.id: [] for case in run.cases}
    for sample in sorted(run.samples, key=lambda s: s.run_idx):
        samples.setdefault(sample.test_case_id, []).append(sample)
    groups = {case.id: case.group for case in run.cases}
    result: dict[str, dict[str, ScoredCase]] = {}
    for metric in sorted(repeats):
        order = sorted(repeats[metric])
        result[metric] = {}
        for case_id, own in samples.items():
            used, unscored = [], []
            for s in own:
                if sparse and (metric, s.id) not in recorded:
                    unscored.append(s.error is not None)
                    continue
                slots = [scores.get((metric, s.id, r)) for r in order]
                used.append(ScoredSample(s.id, slots, s.error is not None))
            result[metric][case_id] = ScoredCase(
                case_id, groups.get(case_id), used, 0 if sparse else len(order), unscored
            )
    return result


def unmeasured(run: Run) -> dict[str, int]:
    """{metric: invalid or missing scores} of the metrics with over 10% of their scores so."""
    found = {}
    for metric, cases in collect_scores(run).items():
        slots = [value for case in cases.values() for value in case.slots]
        missing = sum(value is None for value in slots)
        if missing > _MAX_INVALID * len(slots):
            found[metric] = missing
    return found


def kinds_of(*runs: Run | None) -> dict[str, str]:
    """{metric: kind} as the runs recorded it, the first run first; imported scores have none."""
    kinds: dict[str, str] = {}
    for run in runs:
        for name, described in ((run.lock.get("metrics") if run else None) or {}).items():
            if isinstance(described, Mapping) and isinstance(described.get("kind"), str):
                kinds.setdefault(name, described["kind"])
    return kinds


def check_threshold(pass_threshold: float | Mapping[str, float] | None) -> None:
    """Fail on a threshold outside 0 to 1, before anything is paid for."""
    if pass_threshold is None:
        return
    given = pass_threshold.values() if isinstance(pass_threshold, Mapping) else [pass_threshold]
    if bad := [value for value in given if value is None or not 0 <= value <= 1]:
        raise ValueError(f"pass_threshold must be from 0 to 1, got {bad[0]}")


def thresholds_for(
    names: Iterable[str],
    pass_threshold: float | Mapping[str, float] | None,
    kinds: Mapping[str, str],
) -> dict[str, float]:
    """Pass threshold of every metric: a number for all, or a mapping for some.

    The others get the default of their kind, which may differ from their name.
    """
    check_threshold(pass_threshold)
    if pass_threshold is not None and not isinstance(pass_threshold, Mapping):
        return dict.fromkeys(names, float(pass_threshold))
    result = {n: _KIND_THRESHOLDS.get(kinds.get(n, ""), PASS_THRESHOLD) for n in names}
    given = pass_threshold or {}
    check_names(given, result, "pass_threshold")
    return result | dict(given)


def check_names(given: Iterable[str], known: Iterable[str], what: str) -> None:
    """Fail on metric names that the run does not have, so that typos cannot pass silently."""
    if unknown := sorted(set(given) - set(known)):
        raise ValueError(f"{what} names unknown metrics: {unknown}")


def pass_rates(
    run: Run,
    *,
    min_pass_rate: float | Mapping[str, float] = 1.0,
    pass_threshold: float | Mapping[str, float] | None = None,
) -> list[PassRate]:
    """Passing runs of every case and metric; a run without a valid score does not pass."""
    data = collect_scores(run)
    thresholds = thresholds_for(data, pass_threshold, kinds_of(run))
    if isinstance(min_pass_rate, Mapping):
        check_names(min_pass_rate, data, "min_pass_rate")
        required = dict.fromkeys(data, 1.0) | dict(min_pass_rate)
    else:
        required = dict.fromkeys(data, min_pass_rate)
    result = []
    for metric, cases in data.items():
        for case in cases.values():
            if not case.slots:  # an imported trace this metric never scored
                continue
            passed = sum(v >= thresholds[metric] for v in case.values)
            runs = len(case.samples)
            rate = passed / runs if runs else None
            result.append(
                PassRate(
                    metric=metric,
                    case_id=case.id,
                    passed=passed,
                    runs=runs,
                    invalid=runs - len(case.values),
                    rate=rate,
                    required=required[metric],
                    threshold=thresholds[metric],
                    ok=rate is not None and rate >= required[metric] - 1e-9,
                )
            )
    return result

"""What human labels and stored outputs add to a trust report: agreement, correction, bias."""

from collections.abc import Mapping

import numpy as np

from judgeleague.core.report_types import TrustReport
from judgeleague.trust.bias import MIN_CASES, family_hint, length_hint
from judgeleague.trust.collect import ScoredCase
from judgeleague.trust.correction import corrected_mean
from judgeleague.trust.labels import agreement_over, judged_value


def _human(label: int, scale: str) -> float:
    """A human label as a value in 0-1."""
    return float(label) if scale == "binary" else (label - 1) / 4


def _labelled_cases(scale: str, items: list, cases: dict[str, ScoredCase]) -> dict:
    """{case id: (judge score, human value)} of the labelled items that have a judge score."""
    found: dict[str, list[tuple[float, float]]] = {}
    for case_id, sample_id, label in items:
        value = judged_value(cases[case_id], sample_id)
        if value is not None:
            found.setdefault(case_id, []).append((value, _human(label, scale)))
    return {
        case_id: (float(np.mean([j for j, _ in pairs])), float(np.mean([h for _, h in pairs])))
        for case_id, pairs in found.items()
    }


def _correct(
    report: TrustReport, scored: list[ScoredCase], scale: str, paired: dict, alpha: float
) -> None:
    """Fill the corrected mean, or say why there is none."""
    scores = {c.id: float(np.mean(c.values)) for c in scored}
    result = corrected_mean(scores, paired, {c.id: c.group for c in scored}, alpha)
    report.corrected_n = result.n_labels
    if result.mean is None:
        report.corrected_note = result.reason
        return
    report.corrected_mean, report.corrected_method = result.mean, result.method
    report.corrected_low, report.corrected_high = result.low, result.high
    report.corrected_note = (
        "every case is labelled, so the labels alone give this number"
        if result.method == "labels"
        else "valid only if the labelled cases are a random sample of the evaluated ones"
    )
    if scale == "binary" and any(v not in (0, 1) for c in scored for v in c.values):
        report.corrected_note += (
            "; the labels are pass/fail, so this is the share a human would pass, not a mean score"
        )


def add_bias(
    report: TrustReport,
    scored: list[ScoredCase],
    paired: dict,
    outputs: Mapping[str, str],
    judges: set[str],
    models: set[str],
) -> None:
    """Run the bias checks that the stored data allows."""
    use = [c for c in scored if c.id in paired] if len(paired) >= MIN_CASES else scored
    lengths = [
        float(np.mean([len(outputs[s.id]) for s in c.samples if s.value is not None])) for c in use
    ]
    held = [paired[c.id][1] for c in use] if len(paired) >= MIN_CASES else None
    checks = {
        "length": length_hint(lengths, [float(np.mean(c.values)) for c in use], held),
        "same family": family_hint(judges, models),
    }
    if ran := [name for name, (checked, _) in checks.items() if checked]:
        report.bias_checks = ran
        report.bias_flags = [text for _, text in checks.values() if text]


def add_labels(
    report: TrustReport,
    scored: list[ScoredCase],
    labelled: tuple[str, list],
    cases: dict[str, ScoredCase],
    threshold: float,
    alpha: float,
) -> tuple[dict, str | None]:
    """Fill agreement and corrected mean.

    Returns {case id: (judge score, human value)} and why there is no kappa, if there is none.
    """
    paired = _labelled_cases(*labelled, cases)
    _correct(report, scored, labelled[0], paired, alpha)
    result, _ = agreement_over(*labelled, cases, threshold, alpha)
    report.label_scale, report.n_labels = result.scale, result.n
    report.judge_agreement = result.kappa
    report.judge_agreement_low, report.judge_agreement_high = result.low, result.high
    if rate := result.tpr:
        report.tpr, report.tpr_low, report.tpr_high = rate.mean, rate.low, rate.high
    if rate := result.tnr:
        report.tnr, report.tnr_low, report.tnr_high = rate.mean, rate.low, rate.high
    return paired, result.reason

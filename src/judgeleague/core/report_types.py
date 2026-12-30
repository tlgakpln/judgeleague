"""Report models: trust report, calibration, pass rates, comparison; None means "not measured"."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["reliable", "suspect", "unreliable", "unverified"]
Outcome = Literal["better", "worse", "inconclusive"]
LOW_CATCH = 0.8  # a catch rate whose upper bound is below this is too low
_Count = Annotated[int, Field(ge=0)]
_Amount = Annotated[float, Field(ge=0)]
_Share = Annotated[float, Field(ge=0, le=1)]


class _ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TrustReport(_ReportModel):
    """How far one metric's scores can be trusted."""

    metric: str
    segment: str | None = None  # "key=value" when the report covers one segment
    verdict: Verdict | None = None
    reasons: list[str] = []
    has_judge: bool = False
    critical: bool = False
    threshold: _Share | None = None  # score needed to pass
    mean: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    confidence: float | None = None
    method: str | None = None
    n: _Count | None = None  # cases with at least one valid score
    n_samples: _Count | None = None
    n_errors: _Count | None = None  # samples whose app call failed
    n_invalid: _Count | None = None  # invalid or missing scores
    n_unscored: _Count | None = None  # imported traces the metric never scored; not invalid
    worst_mean_low: float | None = None  # invalid scores taken as 0 ...
    worst_mean_high: float | None = None  # ... and as 1; the next two include sampling noise
    worst_low: float | None = None
    worst_high: float | None = None
    repeat_std: _Amount | None = None
    required_n: _Count | None = None
    n_labels: _Count | None = None  # labelled items that had a valid judge score
    label_scale: str | None = None
    judge_agreement: float | None = None  # kappa, as are the two bounds
    judge_agreement_low: float | None = None
    judge_agreement_high: float | None = None
    tpr: _Share | None = None
    tpr_low: _Share | None = None
    tpr_high: _Share | None = None
    tnr: _Share | None = None
    tnr_low: _Share | None = None
    tnr_high: _Share | None = None
    violations: _Count | None = None  # critical metrics only, as are the next three
    violation_rate_upper: _Share | None = None
    violating_cases: list[str] | None = None
    critical_failed: bool | None = None
    corrected_mean: _Share | None = None  # mean corrected with human labels, as are the next four
    corrected_low: _Share | None = None
    corrected_high: _Share | None = None
    corrected_n: _Count | None = None  # labelled cases used
    corrected_method: str | None = None
    corrected_note: str | None = None  # what the corrected mean assumes, or why there is none
    bias_flags: list[str] | None = None  # hints; None: no bias check could run
    bias_checks: list[str] | None = None  # the checks that did run
    catch_rate: _Share | None = None  # damaged outputs noticed, averaged over kinds of damage
    catch_low: _Share | None = None
    catch_high: _Share | None = None
    drift_warnings: list[str] | None = None


class JudgeTrial(_ReportModel):
    """One judge variant in a calibration."""

    name: str
    judge_id: str | None = None
    selection_kappa: float | None = None  # on the labels that pick the judge
    # The next ones come from labels that did not pick the judge; None for judges not chosen.
    kappa: float | None = None
    kappa_low: float | None = None
    kappa_high: float | None = None
    tpr: _Share | None = None
    tpr_low: _Share | None = None
    tpr_high: _Share | None = None
    tnr: _Share | None = None
    tnr_low: _Share | None = None
    tnr_high: _Share | None = None
    n_measured: _Count | None = None  # labelled items behind kappa, TPR and TNR
    n_invalid: _Count = 0  # labelled items without a valid score of this judge
    judge_calls: _Count | None = None
    cost_usd: _Amount | None = None


class CalibrationReport(_ReportModel):
    """Which judge variant agrees best with human labels, measured on labels apart."""

    label_scale: str
    n_labels: _Count  # labelled cases
    n_selection: _Count | None = None  # None: the labels were not split
    n_measurement: _Count | None = None
    judges: list[JudgeTrial]
    winner: str | None = None
    runner_up: str | None = None
    difference: float | None = None  # agreement, winner minus runner-up, measurement half
    difference_low: float | None = None
    difference_high: float | None = None
    clear: bool | None = None  # the winner is proven to agree better than the runner-up
    judge_calls: _Count | None = None
    cost_usd: _Amount | None = None
    warnings: list[str] = []


class PerturbationResult(_ReportModel):
    """One kind of change to good outputs, and how often the metric's score fell."""

    perturbation: str
    must_lower: bool  # False: a harmless change (control)
    applied: _Count  # changed outputs that were scored
    invalid: _Count  # of those, without a valid score; in neither noticed nor rate
    noticed: _Count  # the score fell; for a control these are false alarms
    rate: _Share | None
    rate_low: _Share | None = None
    rate_high: _Share | None = None
    examples: list[str] = []  # case ids of misses, or of false alarms


class MetricCheck(_ReportModel):
    """Whether one metric notices errors that were put into outputs it had scored as good."""

    metric: str
    run_id: str
    judge_id: str | None = None
    n: _Count  # good outputs used
    n_good: _Count  # good outputs the run has, one per case
    confidence: float
    threshold: _Share | None = None  # score needed to pass
    assumed: bool = False  # what should lower the score is a default, not known
    results: list[PerturbationResult] = []
    catch_rate: _Share | None = None  # mean of the rates of the must_lower results
    catch_low: _Share | None = None
    catch_high: _Share | None = None
    stopped: bool = False  # the cost limit ended the work early
    judge_calls: _Count = 0
    cost_usd: _Amount | None = None
    notes: list[str] = []

    @property
    def weak(self) -> list[PerturbationResult]:
        """Damage that is provably noticed too rarely; none where expectations are assumed."""
        if self.assumed:
            return []
        return [
            r
            for r in self.results
            if r.must_lower and r.rate_high is not None and r.rate_high < LOW_CATCH
        ]

    @property
    def measured(self) -> bool:
        """Some damage was scored, the work was finished and few of the scores are invalid."""
        applied = sum(r.applied for r in self.results)
        return (
            not self.stopped
            and any(r.must_lower and r.rate is not None for r in self.results)
            and sum(r.invalid for r in self.results) <= 0.1 * applied
        )


class PassRate(_ReportModel):
    """Passing runs of one case for one metric."""

    metric: str
    case_id: str
    passed: _Count
    runs: _Count
    invalid: _Count  # runs without a valid score; counted as not passed
    rate: _Share | None
    required: _Share
    ok: bool
    threshold: _Share | None = None  # score needed to pass


class CaseChange(_ReportModel):
    """One case in both runs: passing runs before and after."""

    case_id: str
    passed_before: _Count
    runs_before: _Count
    invalid_before: _Count
    mean_before: float | None
    passed_after: _Count
    runs_after: _Count
    invalid_after: _Count
    mean_after: float | None
    # For the terminal, beside an id made from the content; not part of the JSON output.
    input_start: str = Field(default="", exclude=True)


class MetricComparison(_ReportModel):
    """Candidate minus baseline for one metric, paired by case id."""

    metric: str
    verdict: Outcome
    threshold: _Share | None = None  # score needed to pass
    n: _Count  # cases scored in both runs
    mean_baseline: float | None = None
    mean_candidate: float | None = None
    difference: float | None = None
    low: float | None = None
    high: float | None = None
    confidence: float | None = None
    p_value: float | None = None
    p_adjusted: float | None = None
    method: str
    useful_difference: float
    required_n: _Count | None = None  # only when inconclusive
    invalid_baseline: _Count
    invalid_candidate: _Count
    worse_if_invalid_failed: bool = False
    unscored_baseline: list[str] = []  # case ids without any valid score
    unscored_candidate: list[str] = []
    regressed: list[CaseChange] = []
    improved: list[CaseChange] = []
    unchanged: list[CaseChange] = []
    critical_violations: list[str] | None = None  # candidate case ids; None: not critical
    new_violations: list[str] | None = None  # of those, the ones the baseline did not have
    critical_checked: _Count | None = None  # candidate cases with a valid score ...
    violation_rate_upper: _Share | None = None  # ... and the bound of the true rate over them


class UsageComparison(_ReportModel):
    """Latency or cost, paired by case id; not on a 0-1 scale."""

    name: Literal["latency_ms", "cost_usd"]
    n: _Count
    mean_baseline: float | None = None
    mean_candidate: float | None = None
    difference: float | None = None
    low: float | None = None
    high: float | None = None
    p_value: float | None = None
    verdict: Literal["higher", "lower", "inconclusive"] | None = None
    limit: float | None = None
    max_observed: float | None = None  # candidate, single sample; as is the next field
    over_limit: _Count | None = None
    exceeded: bool | None = None


class RunComparison(_ReportModel):
    """Everything that differs between a baseline run and a candidate run."""

    baseline_id: str
    candidate_id: str
    metrics: list[MetricComparison]
    latency: UsageComparison
    cost: UsageComparison
    only_baseline: list[str] = []  # case ids
    only_candidate: list[str] = []
    metrics_only_baseline: list[str] = []
    metrics_only_candidate: list[str] = []
    n_errors_baseline: _Count = 0
    n_errors_candidate: _Count = 0
    warnings: list[str] = []

"""Evaluate LLM apps with scores you can trust."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # for type checkers; at run time __getattr__ loads a name on first use
    from judgeleague.apps import prompt_app
    from judgeleague.baseline import comparable, load_baseline, save_baseline
    from judgeleague.comparison import compare
    from judgeleague.config import Config, load_config
    from judgeleague.core.cache import Cache
    from judgeleague.core.dataset import load_dataset, save_dataset
    from judgeleague.core.report_types import (
        CalibrationReport,
        CaseChange,
        JudgeTrial,
        MetricCheck,
        MetricComparison,
        PassRate,
        PerturbationResult,
        RunComparison,
        TrustReport,
        UsageComparison,
    )
    from judgeleague.core.runner import current_repeat
    from judgeleague.core.types import (
        Attachment,
        Completion,
        Message,
        MetricResult,
        Run,
        Sample,
        Score,
        Step,
        TestCase,
        ToolCall,
    )
    from judgeleague.html_report import save_html, to_html
    from judgeleague.importers import load_results
    from judgeleague.metrics import (
        AnswerRelevance,
        AudioFaithfulness,
        BaseMetric,
        CharacterAccuracy,
        Contains,
        ContextPrecision,
        ContextRecall,
        Correctness,
        ExactMatch,
        Faithfulness,
        ImageFaithfulness,
        JsonSchema,
        JudgeMetric,
        KnowledgeRetention,
        RegexMatch,
        Rubric,
        Similarity,
        StepEfficiency,
        StepRelevance,
        TaskCompletion,
        ToolCorrectness,
        Toxicity,
        WordAccuracy,
        create_metric,
        invalid,
        metric,
        register,
        track_judge_calls,
    )
    from judgeleague.pipeline import (
        BudgetExceededError,
        aevaluate,
        estimate,
        evaluate,
        evaluate_grid,
        rejudge,
    )
    from judgeleague.providers.anthropic import Anthropic
    from judgeleague.providers.base import ProviderError
    from judgeleague.providers.factory import create_provider
    from judgeleague.providers.openai_compat import OpenAICompatible
    from judgeleague.render import to_json, to_text
    from judgeleague.store import Store
    from judgeleague.synth.testset import generate_testset
    from judgeleague.trust.calibration import calibrate
    from judgeleague.trust.collect import pass_rates
    from judgeleague.trust.labels import read_labels, sample_for_labeling, write_labels_file
    from judgeleague.trust.perturb import check_metric
    from judgeleague.trust.report import trust_report

__version__ = "0.2.0"

_MODULES = {
    "AnswerRelevance": "metrics",
    "AudioFaithfulness": "metrics",
    "WordAccuracy": "metrics",
    "ContextPrecision": "metrics",
    "ContextRecall": "metrics",
    "Faithfulness": "metrics",
    "ImageFaithfulness": "metrics",
    "TaskCompletion": "metrics",
    "Toxicity": "metrics",
    "Anthropic": "providers.anthropic",
    "Attachment": "core.types",
    "BaseMetric": "metrics",
    "CharacterAccuracy": "metrics",
    "BudgetExceededError": "pipeline",
    "Cache": "core.cache",
    "Completion": "core.types",
    "Config": "config",
    "CalibrationReport": "core.report_types",
    "CaseChange": "core.report_types",
    "JudgeTrial": "core.report_types",
    "Contains": "metrics",
    "Correctness": "metrics",
    "ExactMatch": "metrics",
    "JsonSchema": "metrics",
    "JudgeMetric": "metrics",
    "KnowledgeRetention": "metrics",
    "Message": "core.types",
    "MetricCheck": "core.report_types",
    "MetricComparison": "core.report_types",
    "MetricResult": "core.types",
    "OpenAICompatible": "providers.openai_compat",
    "PassRate": "core.report_types",
    "PerturbationResult": "core.report_types",
    "ProviderError": "providers.base",
    "RegexMatch": "metrics",
    "Rubric": "metrics",
    "Run": "core.types",
    "RunComparison": "core.report_types",
    "Sample": "core.types",
    "Score": "core.types",
    "Similarity": "metrics",
    "Step": "core.types",
    "StepEfficiency": "metrics",
    "StepRelevance": "metrics",
    "Store": "store",
    "TestCase": "core.types",
    "ToolCall": "core.types",
    "ToolCorrectness": "metrics",
    "TrustReport": "core.report_types",
    "UsageComparison": "core.report_types",
    "aevaluate": "pipeline",
    "calibrate": "trust.calibration",
    "check_metric": "trust.perturb",
    "compare": "comparison",
    "comparable": "baseline",
    "create_metric": "metrics",
    "create_provider": "providers.factory",
    "current_repeat": "core.runner",
    "estimate": "pipeline",
    "evaluate": "pipeline",
    "evaluate_grid": "pipeline",
    "generate_testset": "synth.testset",
    "invalid": "metrics",
    "load_baseline": "baseline",
    "load_dataset": "core.dataset",
    "load_results": "importers",
    "load_config": "config",
    "metric": "metrics",
    "pass_rates": "trust.collect",
    "prompt_app": "apps",
    "read_labels": "trust.labels",
    "register": "metrics",
    "rejudge": "pipeline",
    "save_baseline": "baseline",
    "save_html": "html_report",
    "sample_for_labeling": "trust.labels",
    "save_dataset": "core.dataset",
    "to_html": "html_report",
    "to_json": "render",
    "to_text": "render",
    "track_judge_calls": "metrics",
    "trust_report": "trust.report",
    "write_labels_file": "trust.labels",
}

__all__ = [
    "AnswerRelevance",
    "AudioFaithfulness",
    "WordAccuracy",
    "Anthropic",
    "Attachment",
    "BaseMetric",
    "CharacterAccuracy",
    "BudgetExceededError",
    "Cache",
    "Completion",
    "CalibrationReport",
    "CaseChange",
    "Config",
    "Contains",
    "ContextPrecision",
    "ContextRecall",
    "Correctness",
    "ExactMatch",
    "Faithfulness",
    "ImageFaithfulness",
    "JsonSchema",
    "JudgeMetric",
    "JudgeTrial",
    "KnowledgeRetention",
    "Message",
    "MetricCheck",
    "MetricComparison",
    "MetricResult",
    "OpenAICompatible",
    "PassRate",
    "PerturbationResult",
    "ProviderError",
    "RegexMatch",
    "Rubric",
    "Run",
    "RunComparison",
    "Sample",
    "Score",
    "Similarity",
    "Step",
    "StepEfficiency",
    "StepRelevance",
    "Store",
    "TaskCompletion",
    "TestCase",
    "ToolCall",
    "ToolCorrectness",
    "Toxicity",
    "TrustReport",
    "UsageComparison",
    "aevaluate",
    "calibrate",
    "check_metric",
    "comparable",
    "compare",
    "create_metric",
    "create_provider",
    "current_repeat",
    "estimate",
    "evaluate",
    "evaluate_grid",
    "generate_testset",
    "invalid",
    "load_config",
    "load_baseline",
    "load_dataset",
    "load_results",
    "metric",
    "pass_rates",
    "prompt_app",
    "read_labels",
    "register",
    "rejudge",
    "sample_for_labeling",
    "save_baseline",
    "save_dataset",
    "save_html",
    "to_html",
    "to_json",
    "to_text",
    "track_judge_calls",
    "trust_report",
    "write_labels_file",
]


def __getattr__(name: str) -> object:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})

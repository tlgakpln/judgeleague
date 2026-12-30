"""Metrics; importing this package registers the built-in kinds."""

from judgeleague.metrics.agent import (
    KnowledgeRetention,
    StepEfficiency,
    StepRelevance,
    TaskCompletion,
    ToolCorrectness,
)
from judgeleague.metrics.base import (
    BaseMetric,
    Metric,
    available_metrics,
    create_metric,
    invalid,
    register,
)
from judgeleague.metrics.function import metric
from judgeleague.metrics.image_text import ImageText
from judgeleague.metrics.json_schema import JsonSchema
from judgeleague.metrics.judge import JudgeMetric, track_judge_calls
from judgeleague.metrics.media import AudioQuality, ImageSize
from judgeleague.metrics.rag import (
    AnswerRelevance,
    AudioFaithfulness,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    ImageFaithfulness,
)
from judgeleague.metrics.reference import Contains, ExactMatch, RegexMatch
from judgeleague.metrics.requirements import Requirements
from judgeleague.metrics.rubric import Correctness, Rubric
from judgeleague.metrics.safety import Toxicity
from judgeleague.metrics.similarity import CharacterAccuracy, Similarity, WordAccuracy
from judgeleague.metrics.speech import SpeechAccuracy
from judgeleague.metrics.video_format import VideoFormat

__all__ = [
    "AnswerRelevance",
    "AudioFaithfulness",
    "AudioQuality",
    "BaseMetric",
    "CharacterAccuracy",
    "Contains",
    "ContextPrecision",
    "ContextRecall",
    "Correctness",
    "ExactMatch",
    "Faithfulness",
    "ImageFaithfulness",
    "ImageSize",
    "ImageText",
    "JsonSchema",
    "JudgeMetric",
    "KnowledgeRetention",
    "Metric",
    "RegexMatch",
    "Requirements",
    "Rubric",
    "Similarity",
    "SpeechAccuracy",
    "StepEfficiency",
    "StepRelevance",
    "TaskCompletion",
    "ToolCorrectness",
    "Toxicity",
    "VideoFormat",
    "WordAccuracy",
    "available_metrics",
    "create_metric",
    "invalid",
    "metric",
    "register",
    "track_judge_calls",
]

"""Metric protocol, shared base class and the registry of metric kinds."""

import copy
import inspect
import math
import re
from collections.abc import Callable
from typing import Any, Protocol, Self, TypeVar

from judgeleague.core.types import MetricResult, Sample, TestCase

_REGISTRY: dict[str, type["BaseMetric"]] = {}
_M = TypeVar("_M", bound=type["BaseMetric"])
_SECRET = re.compile(r"(^|_)(api_?key|password|secret|token|credentials?)$", re.IGNORECASE)


class Metric(Protocol):
    """What the pipeline needs from a metric."""

    name: str  # instance name, unique within a run
    version: str  # bumped whenever scoring behaviour changes; recorded in eval.lock
    judge_id: str | None  # None for metrics that use no model

    async def score(self, case: TestCase, sample: Sample, *, repeat: int = 0) -> MetricResult:
        """Score one sample."""


def invalid(reason: str) -> MetricResult:
    """Build the result for "could not measure", as opposed to a score of 0."""
    # App output may hold lone surrogates, which cannot be stored as UTF-8.
    safe = reason.encode("utf-8", "backslashreplace").decode("utf-8")
    return MetricResult(status="invalid", reason=safe[:300])


def _plain(value: object, where: str) -> object:
    """Copy a value as JSON data, or fail rather than change its meaning."""
    if value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list | tuple):
        return [_plain(item, f"{where}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _plain(item, f"{where}.{key}") for key, item in value.items()}
    raise ValueError(f"{where} ({type(value).__name__}) cannot be written as JSON")


def _option(name: str, value: object) -> object:
    if value is not None and _SECRET.search(name):
        raise ValueError(f"{name} looks like a secret")
    return _plain(value, name)


class BaseMetric:
    """Handles what every metric shares; subclasses implement _evaluate()."""

    kind: str
    version = "1"
    judge_id: str | None = None
    _options: dict[str, object]
    _options_error: str | None

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        """Remember the constructor's options, so that describe() cannot miss one."""
        self = super().__new__(cls)
        self._options, self._options_error = {}, None
        signature = inspect.signature(cls.__init__)
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:  # __init__ is about to report it; copying passes no arguments
            return self
        bound.apply_defaults()
        parameters = list(signature.parameters.values())[1:]
        options = {p.name: bound.arguments[p.name] for p in parameters}
        try:
            for parameter in parameters:
                if parameter.kind is parameter.VAR_KEYWORD:
                    options.update(options.pop(parameter.name))
                elif parameter.kind is parameter.VAR_POSITIONAL and options.pop(parameter.name):
                    raise ValueError(f"*{parameter.name} has no names to describe")
            self._options = {name: _option(name, value) for name, value in options.items()}
        except (ValueError, RecursionError) as error:
            self._options_error = str(error)
        return self

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.kind

    def describe(self) -> dict[str, object]:
        """Kind and options as JSON data; create_metric(**description) builds the same metric.

        Fails on an option that is a secret or not JSON data; such a metric must override this.
        """
        if self._options_error:
            raise ValueError(f"cannot describe metric {self.name!r}: {self._options_error}")
        options = copy.deepcopy(self._options)
        if "name" in options:
            options["name"] = self.name
        return {"kind": self.kind, **options}

    async def score(self, case: TestCase, sample: Sample, *, repeat: int = 0) -> MetricResult:
        """Score one sample; a failed app call or a crashing metric gives an invalid result."""
        if sample.error is not None:
            return invalid(f"app call failed: {sample.error}")
        try:
            return await self._evaluate(case, sample, repeat)
        except Exception as error:
            return invalid(f"{type(error).__name__}: {error}")

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        raise NotImplementedError


def register(kind: str) -> Callable[[_M], _M]:
    """Class decorator that makes a metric available to create_metric()."""

    def add(cls: _M) -> _M:
        if kind in _REGISTRY:
            raise ValueError(f"metric kind {kind!r} is already registered")
        cls.kind = kind
        _REGISTRY[kind] = cls
        return cls

    return add


def available_metrics() -> list[str]:
    """Names accepted by create_metric()."""
    return sorted(_REGISTRY)


def create_metric(kind: str, **options: Any) -> BaseMetric:
    """Build a registered metric from its kind and options."""
    if kind not in _REGISTRY:
        raise ValueError(f"unknown metric {kind!r}; known: {', '.join(available_metrics())}")
    try:
        # Binding first gives "missing a required argument: 'provider'", not a Python signature.
        inspect.signature(_REGISTRY[kind].__init__).bind(None, **options)
        return _REGISTRY[kind](**options)
    except (TypeError, ValueError) as error:
        raise ValueError(f"metric {kind!r}: {error}") from error

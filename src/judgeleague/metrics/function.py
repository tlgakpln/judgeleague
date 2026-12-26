"""Turn a plain function into a metric with @metric."""

import inspect
from collections.abc import Awaitable, Callable
from numbers import Real
from typing import cast, overload

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics.base import _REGISTRY, BaseMetric, invalid, register

_Result = bool | float | MetricResult
_Function = Callable[[TestCase, Sample], _Result | Awaitable[_Result]]


class FunctionMetric(BaseMetric):
    """A metric made by @metric; calling it calls the function."""

    _function: _Function
    _source: tuple[str, str]  # module and name of the function

    def __call__(self, case: TestCase, sample: Sample) -> _Result | Awaitable[_Result]:
        """Call the plain function, for instance in its own unit test."""
        return self._function(case, sample)

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        value = self._function(case, sample)
        if inspect.isawaitable(value):
            value = await value
        if isinstance(value, MetricResult):
            return value
        if hasattr(value, "item"):  # NumPy scalars; its booleans are not numbers
            value = value.item()
        if not isinstance(value, Real):
            return invalid(f"the function returned {value!r}, not a bool, number or MetricResult")
        number = cast(float, value)
        if not 0 <= number <= 1:  # also true for NaN
            return invalid(f"the function returned {value!r}, not a number from 0 to 1")
        return MetricResult(value=float(value))


@overload
def metric(function: _Function, /) -> FunctionMetric: ...
@overload
def metric(*, name: str | None = None) -> Callable[[_Function], FunctionMetric]: ...
def metric(function=None, /, *, name=None):
    """Decorator: (case, sample) -> bool, 0-1 or MetricResult, sync or async, as a metric.

    It is also registered under its name, so create_metric() finds it.
    """
    if function is None:
        return lambda function: _build(function, name)
    return _build(function, name)


def _build(function: _Function, name: str | None) -> FunctionMetric:
    kind = name or function.__name__
    source = (function.__module__, function.__qualname__)
    old = _REGISTRY.get(kind)
    # Running a notebook cell again defines the same function again.
    if old and issubclass(old, FunctionMetric) and old._source == source:
        del _REGISTRY[kind]
    body = {
        "_function": staticmethod(function),
        "_source": source,
        "__doc__": function.__doc__,
        "__module__": function.__module__,
    }
    return register(kind)(type(function.__name__, (FunctionMetric,), body))()

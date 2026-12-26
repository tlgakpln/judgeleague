"""The JSON Schema metric; every pattern that meets model output runs under a time limit."""

import copy
import json
import math
import time
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

import regex

from judgeleague.core.types import MetricResult, Sample, TestCase
from judgeleague.metrics import reference
from judgeleague.metrics.base import BaseMetric, invalid, register

# What is left of the time limit for the output being checked.
_time_left: ContextVar[list[float]] = ContextVar("_time_left")


class _NotJson(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise _NotJson(f"{value} is not valid JSON")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise _NotJson("number out of range")
    return number


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _NotJson("duplicate object key")
    return result


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    opening, newline, rest = stripped.partition("\n")
    if newline and rest.endswith("```") and opening.startswith("```"):
        if opening[3:].strip().lower() in ("", "json"):
            return rest[:-3]
    return text


def _search(pattern: str, text: str) -> bool:
    """re.search() within the time left for this output; raises TimeoutError when it is used up."""
    left = _time_left.get()
    if left[0] <= 0:
        raise TimeoutError
    started = time.perf_counter()
    try:
        found = regex.search(reference._plain_braces(pattern), text, timeout=left[0])
        return found is not None
    finally:
        left[0] -= time.perf_counter() - started


# jsonschema runs these three keywords with the standard re module, which cannot be stopped.


def _pattern(validator, pattern: str, instance: Any, schema: dict) -> Iterator:
    from jsonschema.exceptions import ValidationError

    if validator.is_type(instance, "string") and not _search(pattern, instance):
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _pattern_properties(validator, patterns: dict, instance: Any, schema: dict) -> Iterator:
    if not validator.is_type(instance, "object"):
        return
    for pattern, subschema in patterns.items():
        for key, value in instance.items():
            if _search(pattern, key):
                yield from validator.descend(value, subschema, path=key, schema_path=pattern)


def _additional_properties(validator, allowed, instance: Any, schema: dict) -> Iterator:
    from jsonschema.exceptions import ValidationError

    if not validator.is_type(instance, "object"):
        return
    named = schema.get("properties", {})
    patterns = schema.get("patternProperties", {})
    extras = [
        key for key in instance if key not in named and not any(_search(p, key) for p in patterns)
    ]
    if validator.is_type(allowed, "object"):
        for key in extras:
            yield from validator.descend(instance[key], allowed, path=key)
    elif not allowed and extras:
        names = ", ".join(map(repr, sorted(extras)))
        if patterns:
            verb = "does" if len(extras) == 1 else "do"
            listed = ", ".join(map(repr, sorted(patterns)))
            yield ValidationError(f"{names} {verb} not match any of the regexes: {listed}")
        else:
            verb = "was" if len(extras) == 1 else "were"
            message = f"Additional properties are not allowed ({names} {verb} unexpected)"
            yield ValidationError(message)


def _is_meta_schema(schema: dict) -> bool:
    """One of the schemas of json-schema.org, which ship with jsonschema and are harmless."""
    identifier = str(schema.get("$id", schema.get("id", "")))
    return identifier.startswith(("https://json-schema.org/", "http://json-schema.org/"))


def _guarded(validator: type) -> type:
    """The validator class with the three keywords replaced, for every subschema too."""
    from jsonschema.validators import extend

    guarded = extend(
        validator,
        {
            "pattern": _pattern,
            "patternProperties": _pattern_properties,
            "additionalProperties": _additional_properties,
        },
    )
    original = guarded.evolve

    def evolve(self, **changes):
        schema = changes.get("schema", self.schema)
        # A subschema that names "$schema" would switch back to jsonschema's own keywords.
        if isinstance(schema, dict) and "$schema" in schema and not _is_meta_schema(schema):
            changes["schema"] = {k: v for k, v in schema.items() if k != "$schema"}
        return original(self, **changes)

    guarded.evolve = evolve
    return guarded


def _words(node: object) -> set[str]:
    """Every key used anywhere in a schema."""
    if isinstance(node, dict):
        return set(node).union(*map(_words, node.values()))
    if isinstance(node, list):
        return set().union(*map(_words, node))
    return set()


def _check_refs(schema: dict) -> None:
    """Fail early on a $ref that cannot be resolved without fetching anything."""
    from referencing import Registry, Resource
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DRAFT202012

    root = Resource.from_contents(schema, default_specification=DRAFT202012)
    pending = [(root, Registry().resolver_with_root(root))]
    while pending:
        resource, resolver = pending.pop()
        contents = resource.contents
        ref = contents.get("$ref") if isinstance(contents, dict) else None
        # The standard meta-schemas ship with jsonschema.
        if isinstance(ref, str) and "://json-schema.org/" not in ref:
            try:
                resolver.lookup(ref)
            except Unresolvable as error:
                raise ValueError(
                    f"cannot resolve $ref {ref!r}; remote schemas are never fetched"
                ) from error
        pending += [(sub, resolver.in_subresource(sub)) for sub in resource.subresources()]


@register("json_schema")
class JsonSchema(BaseMetric):
    """The output is JSON that satisfies a schema. $ref is never fetched over the network.

    Patterns are matched with a time limit; an output that exceeds it is invalid.
    """

    def __init__(self, schema: dict, name: str | None = None, allow_fence: bool = False) -> None:
        # Loading jsonschema takes a while, so only those who use it pay.
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
        from jsonschema.validators import validator_for
        from referencing import Registry

        super().__init__(name)
        if not isinstance(schema, dict):
            raise ValueError("schema must be a mapping")
        self.schema = schema = copy.deepcopy(schema)
        validator = validator_for(schema, default=Draft202012Validator)
        try:
            validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"invalid schema: {error.message}") from error
        if {"patternProperties", "unevaluatedProperties"} <= _words(schema):
            raise ValueError(
                "unevaluatedProperties cannot be combined with patternProperties: its pattern "
                "matching cannot be stopped; use additionalProperties"
            )
        _check_refs(schema)
        # An explicit registry switches off jsonschema's automatic remote retrieval.
        # "$schema" is dropped because a $ref back to it would restore the original keywords.
        rules = {key: value for key, value in schema.items() if key != "$schema"}
        self._validator = _guarded(validator)(rules, registry=Registry())
        self.allow_fence = allow_fence

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        from jsonschema.exceptions import best_match
        from referencing.exceptions import Unresolvable

        text = _strip_fence(sample.output) if self.allow_fence else sample.output
        limit = reference._REGEX_TIMEOUT
        token = _time_left.set([limit])
        try:
            data = json.loads(
                text,
                parse_constant=_reject_constant,
                parse_float=_finite_float,
                object_pairs_hook=_unique_keys,
            )
            error = best_match(self._validator.iter_errors(data))
            if error is None:
                return MetricResult(value=1)
            reason = f"{error.json_path}: {error.message}"
        except (json.JSONDecodeError, _NotJson) as problem:
            reason = f"not valid JSON: {problem}"
        except TimeoutError:
            return invalid(f"matching the patterns of the schema took over {limit:g} s")
        except RecursionError:
            return invalid("output or schema is nested too deeply to check")
        except Unresolvable:
            return invalid("the schema has a reference that cannot be resolved")
        except (ValueError, ArithmeticError) as problem:  # e.g. an integer too long to parse
            return invalid(f"could not check the output: {problem}")
        finally:
            _time_left.reset(token)
        safe = reason.encode("utf-8", "backslashreplace").decode("utf-8")
        return MetricResult(value=0, reason=safe[:300])

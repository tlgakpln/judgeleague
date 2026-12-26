"""Tests for the JSON Schema metric."""

import asyncio
import socket
import time
import urllib.request

import pytest

from judgeleague.core.types import Sample, TestCase
from judgeleague.metrics.json_schema import JsonSchema


def _score(metric, output):
    result = asyncio.run(
        metric.score(TestCase(id="c", input="q"), Sample(test_case_id="c", output=output))
    )
    assert (result.value == 1) == (result.reason is None)
    return result.value if result.status == "ok" else "invalid"


_SCHEMA = {
    "type": "object",
    "properties": {"n": {"$ref": "#/$defs/n"}},
    "required": ["n"],
    "$defs": {"n": {"type": "integer"}},
}


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ('{"n": 1}', 1),
        ('{"n": "1"}', 0),
        ("{}", 0),
        ("not json", 0),
        ("", 0),
        ('{"n": NaN}', 0),
        ('{"n": 1, "x": -Infinity}', 0),
        ('{"n": 1, "x": 1e999}', 0),
        ('{"n": 1, "n": 2}', 0),
        ('{"n": "\\ud800"}', 0),
        ('```json\n{"n": 1}\n```', 0),
        ('{"n": ' + "1" * 5000 + "}", "invalid"),
    ],
)
def test_json_schema(output, value):
    assert _score(JsonSchema(_SCHEMA), output) == value


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ('```json\n{"n": 1}\n```', 1),
        (' ```\n{"n": 1}```\n', 1),
        ('{"n": 1}', 1),
        ('Here:\n```json\n{"n": 1}\n```', 0),
        ('```python\n{"n": 1}\n```', 0),
    ],
)
def test_json_schema_fence(output, value):
    assert _score(JsonSchema(_SCHEMA, allow_fence=True), output) == value


def test_deep_nesting_does_not_crash():
    schema = {"type": "array", "items": {"$ref": "#"}}
    assert _score(JsonSchema(schema), "[" * 100_000 + "]" * 100_000) == "invalid"


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "nope"},
        [],
        {"$ref": "https://example.test/s.json"},
        {"properties": {"a": {"$ref": "other.json"}}},
        {"$ref": "#/$defs/missing"},
    ],
)
def test_json_schema_configuration_errors(monkeypatch, schema):
    def no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    with pytest.raises(ValueError):
        JsonSchema(schema)


def test_refs_relative_to_an_embedded_id_resolve():
    schema = {
        "$id": "https://example.test/root",
        "$ref": "child",
        "$defs": {"c": {"$id": "child", "type": "string"}},
    }
    assert _score(JsonSchema(schema), '"a"') == 1
    assert _score(JsonSchema(schema), "1") == 0


_CATASTROPHIC = r"(a|aa)+$"
_EVIL = "a" * 60 + "b"
_DRAFT = "https://json-schema.org/draft/2020-12/schema"
_BY_KEY = {"patternProperties": {_CATASTROPHIC: {"type": "integer"}}}


@pytest.mark.parametrize(
    ("schema", "output"),
    [
        ({"pattern": _CATASTROPHIC}, f'"{_EVIL}"'),
        (_BY_KEY, f'{{"{_EVIL}": 1}}'),
        ({**_BY_KEY, "additionalProperties": False}, f'{{"{_EVIL}": 1}}'),
        ({"additionalProperties": False, **_BY_KEY}, f'{{"{_EVIL}": 1}}'),
        ({"propertyNames": {"pattern": _CATASTROPHIC}}, f'{{"{_EVIL}": 1}}'),
        ({"$schema": _DRAFT, "pattern": _CATASTROPHIC, "items": {"$ref": "#"}}, f'["{_EVIL}"]'),
        # A subschema that names its dialect must not fall back to the standard re module.
        ({"items": {"$schema": _DRAFT, **_BY_KEY}}, f'[{{"{_EVIL}": 1}}]'),
        (
            {"$defs": {"d": {"$schema": _DRAFT, **_BY_KEY}}, "$ref": "#/$defs/d"},
            f'{{"{_EVIL}": 1}}',
        ),
        ({"$schema": "http://json-schema.org/draft-07/schema#", **_BY_KEY}, f'{{"{_EVIL}": 1}}'),
    ],
)
def test_endless_matching_is_invalid(monkeypatch, schema, output):
    monkeypatch.setattr("judgeleague.metrics.reference._REGEX_TIMEOUT", 0.05)
    started = time.monotonic()
    assert _score(JsonSchema(schema), output) == "invalid"
    assert time.monotonic() - started < 5


def test_time_limit_covers_all_keys_of_one_output(monkeypatch):
    monkeypatch.setattr("judgeleague.metrics.reference._REGEX_TIMEOUT", 0.2)
    output = "{" + ", ".join(f'"{_EVIL}{i}b": 1' for i in range(200)) + "}"
    started = time.monotonic()
    assert _score(JsonSchema(_BY_KEY), output) == "invalid"
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ('{"x_a": 1, "name": "n"}', 1),
        ('{"x_a": "1"}', 0),
        ('{"other": 1}', 0),
    ],
)
def test_pattern_and_additional_properties_keep_their_meaning(output, value):
    schema = {
        "properties": {"name": {"type": "string"}},
        "patternProperties": {"^x_": {"type": "integer"}},
        "additionalProperties": False,
    }
    assert _score(JsonSchema(schema), output) == value


def test_additional_properties_schema_applies_to_unmatched_keys():
    schema = {"patternProperties": {"^x_": {}}, "additionalProperties": {"type": "integer"}}
    assert _score(JsonSchema(schema), '{"x_a": "s", "n": 1}') == 1
    assert _score(JsonSchema(schema), '{"n": "s"}') == 0


def test_pattern_properties_with_unevaluated_properties_is_refused():
    schema = {"allOf": [{"patternProperties": {"^a": {}}}], "unevaluatedProperties": False}
    with pytest.raises(ValueError, match="unevaluatedProperties"):
        JsonSchema(schema)


def test_pattern_still_scores_and_ignores_later_changes():
    schema = {"$schema": "http://json-schema.org/draft-07/schema#", "pattern": "^a"}
    metric = JsonSchema(schema)
    schema["pattern"] = "^b"
    assert (_score(metric, '"ab"'), _score(metric, '"ba"'), _score(metric, "1")) == (1, 0, 1)

"""Tests for the completion cache."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from judgeleague.core.cache import Cache
from judgeleague.core.types import Completion


def _completion(stop_reason="stop", text="t"):
    return Completion(
        text=text,
        model="m",
        stop_reason=stop_reason,
        input_tokens=1,
        output_tokens=1,
        latency_ms=1,
    )


def test_key_depends_on_every_field_and_on_nested_order(tmp_path):
    cache = Cache(tmp_path)
    requests = [
        {"body": {"a": 1, "b": 2}, "repeat": 0},
        {"body": {"b": 2, "a": 1}, "repeat": 0},
        {"body": {"a": 1, "b": 2}, "repeat": 1},
    ]
    assert len({cache.key(request) for request in requests}) == 3
    assert cache.key(requests[0]) == cache.key(dict(requests[0]))


def test_flag_and_cost_belong_to_the_call_not_the_entry(tmp_path):
    cache = Cache(tmp_path)
    cache.put("k", _completion().model_copy(update={"cost_usd": 3.0}))
    found = cache.get("k")
    assert (found.cached, found.cost_usd) == (True, None)
    assert "cost" not in (tmp_path / "k.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("stop_reason", ["stop", "length", "refusal", "other"])
def test_only_usable_answers_are_stored(tmp_path, stop_reason):
    cache = Cache(tmp_path / "c")
    cache.put("k", _completion(stop_reason))
    assert (cache.get("k") is not None) == (stop_reason in ("stop", "length"))


@pytest.mark.parametrize(
    "content",
    ["", "{", "[]", "null", '{"version": 0}', '{"version": 2, "completion": {"text": "old"}}'],
)
def test_corrupt_or_outdated_entry_is_a_miss(tmp_path, content):
    (tmp_path / "k.json").write_text(content, encoding="utf-8")
    assert Cache(tmp_path).get("k") is None


def test_concurrent_use_leaves_a_whole_entry_and_no_temp_files(tmp_path):
    cache = Cache(tmp_path)

    def work(number):
        cache.put("k", _completion(text=str(number) * 5000))
        found = cache.get("k")
        assert found is None or found.model == "m"

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(100)))
    assert [p.name for p in tmp_path.iterdir()] == ["k.json"]
    assert cache.get("k") is not None


def test_the_default_folder_keeps_itself_out_of_git(tmp_path):
    Cache(tmp_path / ".judgeleague" / "cache").put("k", _completion())
    assert (tmp_path / ".judgeleague" / ".gitignore").read_text() == "*\n"
    Cache(tmp_path / "mine" / "cache").put("k", _completion())
    assert not (tmp_path / "mine" / ".gitignore").exists()

"""Tests for eval.lock."""

from judgeleague.core.lockfile import dataset_hash, diff_locks, merge_locks, read_lock, write_lock
from judgeleague.core.types import Attachment, TestCase


def _lock(**changes):
    lock = {
        "lock_version": 1,
        "judgeleague": "1",
        "dataset": {"cases": 1, "sha256": "d"},
        "repeats": 1,
        "metrics": {"m": {"kind": "exact_match", "version": "1", "strip": True}},
        "judges": {},
        "canary": {},
    }
    return lock | changes


def test_dataset_hash_ignores_order_and_folder(tmp_path):
    def case(folder, data):
        (tmp_path / folder).mkdir(exist_ok=True)
        path = tmp_path / folder / "a.png"
        path.write_bytes(data)
        return TestCase(id="a", input="q", attachments=[Attachment.from_path(path)])

    other = TestCase(id="b", input="q")
    one, two = case("x", b"1"), case("y", b"1")
    assert dataset_hash([one, other]) == dataset_hash([other, two])
    assert dataset_hash([one]) != dataset_hash([case("z", b"2")])


def test_only_metric_versions_are_drift_without_a_judge():
    new = _lock(metrics={"m": {"kind": "exact_match", "version": "2", "strip": False}})
    drift, other = diff_locks(_lock(), new)
    assert drift == ["metric 'm': version changed from 1 to 2"]
    assert other == ["metric 'm': option 'strip' changed"]
    assert diff_locks(_lock(), _lock()) == ([], [])


def test_write_read_and_merge(tmp_path):
    judge = {"provider": "p", "base_url": None, "models": ["b"], "fingerprints": []}
    first = _lock(judges={"m": judge})
    second = _lock(judges={"m": judge | {"models": ["a"]}})
    merged = merge_locks([first, second])
    assert merged["judges"]["m"]["models"] == ["a", "b"] and judge["models"] == ["b"]
    path = tmp_path / "eval.lock"
    assert read_lock(path) is None
    write_lock(path, merged)
    assert read_lock(path) == merged
    assert path.read_text("utf-8").index('"canary"') < path.read_text("utf-8").index('"dataset"')

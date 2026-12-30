"""eval.lock: what produced the scores, written once and compared with later runs."""

import copy
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from judgeleague.core.dataset import _map_uris
from judgeleague.core.types import TestCase

LOCK_VERSION = 1
_CANARY_CHANGES = 2  # one flipped verdict can be chance; two are a warning
_MAPPINGS = ("dataset", "metrics", "judges")


def _sha256(value: object) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _content(uri: str) -> str:
    """A local attachment counts by its bytes, not by where this machine keeps it."""
    try:
        with open(uri, "rb") as file:
            return "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
    except (OSError, ValueError):  # ValueError: a name that no file can have
        return Path(uri).name


def dataset_hash(cases: Sequence[TestCase]) -> str:
    """Hash of the test cases; their order and the folder they sit in do not matter."""
    rows = (_map_uris(case, _content).model_dump(mode="json") for case in cases)
    return _sha256(sorted(rows, key=lambda row: row["id"]))


def config_hash(lock: dict) -> str:
    """Hash of dataset content, metrics and repeats. The app's code is not part of it."""
    return _sha256({key: lock[key] for key in ("dataset", "metrics", "repeats")})


def read_lock(path: str | Path) -> dict | None:
    """The stored lock, or None if there is no file; an unusable one is an error."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    try:
        lock = json.loads(text)
        version = lock["lock_version"]
        if not isinstance(version, int):
            raise ValueError("lock_version is not a number")
        if version <= LOCK_VERSION:
            lock.setdefault("canary", {})
            if not all(isinstance(lock[key], dict) for key in (*_MAPPINGS, "canary")):
                raise ValueError("a section is not a mapping")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(
            f"cannot read {path} ({type(error).__name__}: {error}); "
            "delete it or pass update_lock=True"
        ) from error
    if version > LOCK_VERSION:
        raise ValueError(f"{path} was written by a newer judgeleague; upgrade judgeleague")
    return lock


def write_lock(path: str | Path, lock: dict) -> None:
    """Write the lock atomically, with sorted keys so that diffs stay small."""
    path = Path(path)
    text = json.dumps(lock, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def merge_locks(locks: Sequence[dict]) -> dict:
    """One lock for runs of the same configuration: every judge model any of them saw."""
    merged = copy.deepcopy(locks[0])
    for lock in locks[1:]:
        for name, judge in merged["judges"].items():
            for key in ("models", "fingerprints"):
                judge[key] = sorted({*judge[key], *lock["judges"][name][key]})
        merged["canary"] = merged["canary"] or copy.deepcopy(lock["canary"])
    return merged


def _quoted(values) -> str:
    return ", ".join(repr(value) for value in sorted(values))


def _diff_metric(name: str, old: dict, new: dict, judged: bool) -> tuple[list[str], list[str]]:
    drift: list[str] = []
    other: list[str] = []
    before, after = old["metrics"][name], new["metrics"][name]
    for key in sorted(set(before) | set(after)):
        a, b = before.get(key), after.get(key)
        if a == b:
            continue
        if key == "version":
            drift.append(f"metric {name!r}: version changed from {a} to {b}")
            continue
        if key == "provider":
            text = f"metric {name!r}: the judge changed from {a} to {b}"
        elif key in ("prompt_sha256", "prompt_version"):
            text = f"metric {name!r}: the judge prompt changed"
        else:
            text = f"metric {name!r}: option {key!r} changed"
        target = drift if judged else other
        if text not in target:
            target.append(text)
    a, b = old["judges"].get(name), new["judges"].get(name)
    if a and b:
        if a["base_url"] != b["base_url"]:
            drift.append(
                f"metric {name!r}: the judge endpoint changed from {a['base_url']} to "
                f"{b['base_url']}"
            )
        for key, label in (("models", "model"), ("fingerprints", "fingerprint")):
            # Only something not seen before counts: a run may well see fewer of them.
            if a[key] and (unseen := set(b[key]) - set(a[key])):
                drift.append(
                    f"metric {name!r}: the judge API now returns {label} {_quoted(unseen)}, "
                    f"not {_quoted(a[key])}"
                )
    return drift, other


def _diff_canary(old: dict, new: dict) -> tuple[list[str], list[str]]:
    drift: list[str] = []
    other: list[str] = []
    for judge, now in sorted(new.items()):
        then = old.get(judge)
        if then is None:
            other.append(
                f"canary: eval.lock has no verdicts for judge {judge}; "
                "pass update_lock=True to record them"
            )
            continue
        if then["prompt_sha256"] != now["prompt_sha256"]:
            drift.append(f"canary: the canary prompt changed for judge {judge}; not compared")
            continue
        pairs = list(zip(then["verdicts"], now["verdicts"], strict=False))
        changed = [str(i) for i, (a, b) in enumerate(pairs, 1) if a and b and a != b]
        if len(changed) >= _CANARY_CHANGES:
            drift.append(
                f"canary: judge {judge} changed its verdict on {len(changed)} of {len(pairs)} "
                f"fixed items (items {', '.join(changed)})"
            )
        if (silent := now["verdicts"].count(None)) >= _CANARY_CHANGES:
            other.append(f"canary: judge {judge} gave no verdict on {silent} items")
    return drift, other


def diff_locks(old: dict, new: dict) -> tuple[list[str], list[str]]:
    """What changed, in words: (judge or metric drift, other differences)."""
    drift: list[str] = []
    other: list[str] = []
    if old.get("judgeleague") != new.get("judgeleague"):
        other.append(
            f"judgeleague changed from {old.get('judgeleague')} to {new.get('judgeleague')}"
        )
    a, b = old["dataset"], new["dataset"]
    if a.get("cases") != b.get("cases"):
        other.append(f"the number of cases changed from {a.get('cases')} to {b.get('cases')}")
    elif a.get("sha256") != b.get("sha256"):
        other.append("the dataset content changed")
    if old.get("repeats") != new.get("repeats"):
        other.append(f"repeats changed from {old.get('repeats')} to {new.get('repeats')}")
    for name in sorted(set(old["metrics"]) | set(new["metrics"])):
        if name not in old["metrics"]:
            other.append(f"metric {name!r} is new")
        elif name not in new["metrics"]:
            other.append(f"metric {name!r} is no longer used")
        else:
            judged = name in old["judges"] or name in new["judges"]
            for found, target in zip(
                _diff_metric(name, old, new, judged), (drift, other), strict=True
            ):
                target.extend(found)
    for found, target in zip(
        _diff_canary(old["canary"], new["canary"]), (drift, other), strict=True
    ):
        target.extend(found)
    return drift, other

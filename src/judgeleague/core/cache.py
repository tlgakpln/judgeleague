"""Disk cache for completions, keyed by everything that determines the answer."""

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from judgeleague.core.types import Completion

_VERSION = 2
_PER_CALL = {"cached", "cost_usd"}  # facts about a call, not about the answer


class Cache:
    """One JSON file per completion."""

    def __init__(self, directory: str | Path = ".judgeleague/cache") -> None:
        self.directory = Path(directory)

    def key(self, request: Mapping[str, object]) -> str:
        """Hash a request as sent, with file digests for file data and no credentials."""
        # Nested order is kept: a model sees the order of, say, JSON Schema properties.
        canonical = json.dumps(request, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Completion | None:
        """Return the stored completion; a missing, corrupt or outdated entry is None."""
        try:
            entry = json.loads((self.directory / f"{key}.json").read_bytes())
            if entry["version"] != _VERSION:
                return None
            return Completion.model_validate({**entry["completion"], "cached": True})
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def put(self, key: str, completion: Completion) -> None:
        """Store a usable completion atomically; refusals and the like are skipped."""
        if completion.stop_reason not in ("stop", "length"):
            return
        answer = completion.model_dump(mode="json", exclude=_PER_CALL)
        entry = {"version": _VERSION, "completion": answer}
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            ignore_in_git(self.directory.parent)
            handle, temporary = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(entry, file)
            os.replace(temporary, self.directory / f"{key}.json")
        except OSError:
            # Losing a cache entry is fine; losing the paid-for answer is not. On Windows
            # the replace fails while another reader or writer holds the target open.
            if temporary:
                Path(temporary).unlink(missing_ok=True)


def ignore_in_git(folder: Path) -> None:
    """Keep a .judgeleague folder, which holds raw data and answers, out of git."""
    if folder.resolve().name != ".judgeleague":
        return  # never write into a folder of the user's own
    try:
        with open(folder / ".gitignore", "x", encoding="utf-8") as file:
            file.write("*\n")
    except FileExistsError:
        pass

"""SQLite persistence for runs, cases, samples and scores."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from judgeleague.core.cache import ignore_in_git
from judgeleague.core.types import Run, RunSummary, Sample, Score

_SCHEMA_VERSION = 1
# Run fields kept together as JSON in runs.info.
_INFO = (
    "drift_warnings",
    "judge_calls",
    "judge_input_tokens",
    "judge_output_tokens",
    "judge_cost_usd",
)
# Score positions written by add_result start far above the ones save_run numbers from 0.
_SCORES_PER_SAMPLE = 1_000_000
_SCHEMA = (
    """CREATE TABLE runs (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL, name TEXT,
        config_hash TEXT NOT NULL, lock TEXT NOT NULL,
        complete INTEGER NOT NULL, info TEXT NOT NULL)""",
    """CREATE TABLE cases (
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, id TEXT NOT NULL, data TEXT NOT NULL,
        PRIMARY KEY (run_id, id))""",
    """CREATE TABLE samples (
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        position INTEGER NOT NULL, id TEXT NOT NULL, data TEXT NOT NULL,
        PRIMARY KEY (run_id, id))""",
    """CREATE TABLE scores (
        run_id TEXT NOT NULL, position INTEGER NOT NULL,
        sample_id TEXT NOT NULL, data TEXT NOT NULL,
        PRIMARY KEY (run_id, position),
        FOREIGN KEY (run_id, sample_id) REFERENCES samples(run_id, id) ON DELETE CASCADE)""",
    "CREATE INDEX scores_by_sample ON scores (run_id, sample_id)",
)


class Store:
    """Runs kept in one SQLite file; every call opens and closes its own connection."""

    def __init__(self, path: str | Path = ".judgeleague/runs.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ignore_in_git(self.path.parent)
        with self._transaction(write=True) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION:d}")

    @contextmanager
    def _transaction(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path} has schema version {version}, newer than the supported "
                    f"{_SCHEMA_VERSION}; upgrade judgeleague"
                )
            # The layout changed before the first release without a new version number.
            if (
                version == _SCHEMA_VERSION
                and not db.execute(
                    "SELECT 1 FROM pragma_table_info('runs') WHERE name = 'complete'"
                ).fetchone()
            ):
                raise RuntimeError(
                    f"{self.path} has an old or foreign database layout; "
                    "move or delete it, or use another path"
                )
            yield db
            db.execute("COMMIT")
        finally:
            db.close()  # rolls back anything not committed

    def save_run(self, run: Run, overwrite: bool = False) -> None:
        """Store a run atomically; an existing id is replaced only with overwrite=True."""
        run = Run.model_validate(run.model_dump())  # lists may have changed since creation
        with self._transaction(write=True) as db:
            if db.execute("SELECT 1 FROM runs WHERE id = ?", (run.id,)).fetchone():
                if not overwrite:
                    raise ValueError(f"run {run.id!r} already exists; pass overwrite=True")
                db.execute("DELETE FROM runs WHERE id = ?", (run.id,))
            created = run.created_at.isoformat(timespec="microseconds")
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run.id, created, run.name, run.config_hash, *_state(run)),
            )
            db.executemany(
                "INSERT INTO cases VALUES (?, ?, ?, ?)",
                [(run.id, i, c.id, c.model_dump_json()) for i, c in enumerate(run.cases)],
            )
            db.executemany(
                "INSERT INTO samples VALUES (?, ?, ?, ?)",
                [(run.id, i, s.id, s.model_dump_json()) for i, s in enumerate(run.samples)],
            )
            db.executemany(
                "INSERT INTO scores VALUES (?, ?, ?, ?)",
                [(run.id, i, s.sample_id, s.model_dump_json()) for i, s in enumerate(run.scores)],
            )

    def add_result(self, run: Run, position: int, sample: Sample, scores: list[Score]) -> None:
        """Add one finished sample with its scores to a stored run, atomically.

        position orders the samples. The run's own fields are saved in the same step.
        """
        first = (position + 1) * _SCORES_PER_SAMPLE
        with self._transaction(write=True) as db:
            self._update(db, run)
            db.execute(
                "INSERT INTO samples VALUES (?, ?, ?, ?)",
                (run.id, position, sample.id, sample.model_dump_json()),
            )
            db.executemany(
                "INSERT INTO scores VALUES (?, ?, ?, ?)",
                [(run.id, first + i, sample.id, s.model_dump_json()) for i, s in enumerate(scores)],
            )

    def update_run(self, run: Run) -> None:
        """Save lock, completeness, drift warnings and judge usage of a stored run."""
        with self._transaction(write=True) as db:
            self._update(db, run)

    def _update(self, db: sqlite3.Connection, run: Run) -> None:
        query = "UPDATE runs SET lock = ?, complete = ?, info = ? WHERE id = ?"
        if not db.execute(query, (*_state(run), run.id)).rowcount:
            raise KeyError(run.id)

    def get_run(self, run_id: str) -> Run:
        """Load a run; raise KeyError if there is none. An unfinished one has complete=False."""
        with self._transaction() as db:
            row = db.execute(
                "SELECT created_at, name, config_hash, lock, complete, info FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            cases = db.execute(
                "SELECT data FROM cases WHERE run_id = ? ORDER BY position", (run_id,)
            ).fetchall()
            samples = db.execute(
                "SELECT data FROM samples WHERE run_id = ? ORDER BY position", (run_id,)
            ).fetchall()
            scores = db.execute(
                "SELECT data FROM scores WHERE run_id = ? ORDER BY position", (run_id,)
            ).fetchall()
        created_at, name, config_hash, lock, complete, info = row
        return Run(
            **json.loads(info),
            complete=bool(complete),
            id=run_id,
            created_at=created_at,
            name=name,
            config_hash=config_hash,
            lock=json.loads(lock),
            cases=[json.loads(data) for (data,) in cases],
            samples=[json.loads(data) for (data,) in samples],
            scores=[json.loads(data) for (data,) in scores],
        )

    def list_runs(self) -> list[RunSummary]:
        """Summarise stored runs, newest first."""
        with self._transaction() as db:
            rows = db.execute(
                """SELECT id, created_at, name, config_hash,
                    (SELECT COUNT(*) FROM samples WHERE run_id = runs.id),
                    (SELECT COUNT(*) FROM scores WHERE run_id = runs.id), complete
                FROM runs ORDER BY created_at DESC, rowid DESC"""
            ).fetchall()
        return [RunSummary(**dict(zip(RunSummary.model_fields, row, strict=True))) for row in rows]

    def delete_run(self, run_id: str) -> None:
        """Delete a run with everything in it; raise KeyError if there is none."""
        with self._transaction(write=True) as db:
            if not db.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount:
                raise KeyError(run_id)


def _state(run: Run) -> tuple[str, bool, str]:
    info = {name: getattr(run, name) for name in _INFO}
    return json.dumps(run.lock), run.complete, json.dumps(info)

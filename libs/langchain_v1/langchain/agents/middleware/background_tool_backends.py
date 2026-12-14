"""Storage contracts and adapters for background tool execution."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, NotRequired, Protocol, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path


TerminalStatus = Literal["succeeded", "failed", "cancelled"]
BackgroundToolStatus = Literal["queued", "running", "cancel_requested", TerminalStatus]
_MAX_PROGRESS_BYTES = 16_384
DEFAULT_LEASE_MS = 30_000
_WORKER_LOST = '{"error":"worker_lost_outcome_unknown"}'
_CANCELLED_IN_QUEUE = '{"reason":"cancelled_before_start"}'


@dataclass(frozen=True)
class BackgroundToolJob:
    """A tool invocation identified by a stable, application-supplied key."""

    id: str
    name: str
    args_json: str
    supports_running_cancel: bool = False


class BackgroundToolResult(TypedDict):
    """A terminal event delivered to the originating agent thread."""

    type: Literal["background_tool_result"]
    job_id: str
    tool_call_id: str
    tool: str
    status: TerminalStatus
    output: Any


class BackgroundToolSnapshot(TypedDict):
    """Thread-scoped lifecycle state and the latest optional progress report."""

    job_id: str
    tool: str
    status: BackgroundToolStatus
    progress: Any
    output: Any
    can_cancel: bool
    cancel_outcome: NotRequired[Literal["unsupported"]]


class BackgroundToolBackend(Protocol):
    """Durable backend for opted-in tools; separate from graph checkpoints.

    A job moves from queued to running to one terminal state. A job that may
    have executed is never automatically replayed after a worker disappears.
    """

    async def submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        """Insert a job once; identical replay is safe and conflicting replay fails."""
        ...

    async def claim(
        self,
        names: tuple[str, ...],
        *,
        lease_token: str | None = None,
        lease_ms: int = DEFAULT_LEASE_MS,
    ) -> BackgroundToolJob | None:
        """Atomically claim the oldest available job for the registered names."""
        ...

    async def finish(
        self, job_id: str, status: TerminalStatus, output: str, *, lease_token: str | None = None
    ) -> bool:
        """Store JSON output only for a running job; return whether it changed."""
        ...

    async def completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        """Read terminal results for this thread, excluding checkpointed IDs."""
        ...

    async def status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Read the current state for a job belonging to this thread."""
        ...

    async def cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Cancel a queued job or request that a running job stop."""
        ...

    async def report_progress(
        self, job_id: str, progress: str, *, lease_token: str | None = None
    ) -> bool:
        """Replace a running job's progress using a bounded JSON snapshot."""
        ...

    async def renew_lease(self, job_id: str, lease_token: str, *, lease_ms: int) -> bool:
        """Extend an active worker lease without resurrecting an expired claim."""
        ...

    async def cancellation_requested(self, job_id: str) -> bool:
        """Let the worker check for cancellation without altering the job."""
        ...


def _snapshot(
    job_id: str,
    name: str,
    status: BackgroundToolStatus,
    progress: str | None,
    output: str | None,
    *,
    supports_running_cancel: bool,
) -> BackgroundToolSnapshot:
    return {
        "job_id": job_id,
        "tool": name,
        "status": status,
        "progress": json.loads(progress) if progress is not None else None,
        "output": json.loads(output) if output is not None else None,
        "can_cancel": status == "queued" or (status == "running" and supports_running_cancel),
    }


def _cancellation_snapshot(
    snapshot: BackgroundToolSnapshot | None,
) -> BackgroundToolSnapshot | None:
    if snapshot is not None and snapshot["status"] == "running" and not snapshot["can_cancel"]:
        snapshot["cancel_outcome"] = "unsupported"
    return snapshot


def _result(
    job_id: str, call_id: str, name: str, status: TerminalStatus, output_json: str
) -> BackgroundToolResult:
    return {
        "type": "background_tool_result",
        "job_id": job_id,
        "tool_call_id": call_id,
        "tool": name,
        "status": status,
        "output": json.loads(output_json),
    }


class _ThreadedBackend(ABC):
    """Run synchronous driver calls outside the graph's event loop."""

    async def submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        """Persist a job before returning its acceptance receipt."""
        await asyncio.to_thread(self._submit, job, thread_id, call_id)

    async def claim(
        self,
        names: tuple[str, ...],
        *,
        lease_token: str | None = None,
        lease_ms: int = DEFAULT_LEASE_MS,
    ) -> BackgroundToolJob | None:
        """Take ownership of one available job."""
        if lease_token is not None and (not lease_token or lease_ms <= 0):
            msg = "A worker lease requires a nonempty token and a positive duration"
            raise ValueError(msg)
        return await asyncio.to_thread(self._claim, names, lease_token, lease_ms) if names else None

    async def finish(
        self, job_id: str, status: TerminalStatus, output: str, *, lease_token: str | None = None
    ) -> bool:
        """Commit a terminal result for a running job."""
        if status not in ("succeeded", "failed", "cancelled"):
            msg = "Invalid terminal status"
            raise ValueError(msg)
        json.loads(output)
        return await asyncio.to_thread(self._finish, job_id, status, output, lease_token)

    async def completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        """Read results that have not yet been committed to the thread checkpoint."""
        return await asyncio.to_thread(self._completed, thread_id, seen)

    async def status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Read the current thread-scoped job snapshot."""
        return await asyncio.to_thread(self._status, thread_id, job_id)

    async def cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Cancel queued work or request cooperative cancellation."""
        return await asyncio.to_thread(self._cancel, thread_id, job_id)

    async def report_progress(
        self, job_id: str, progress: str, *, lease_token: str | None = None
    ) -> bool:
        """Replace the current progress snapshot while the job is running."""
        if len(progress.encode()) > _MAX_PROGRESS_BYTES:
            msg = "Background tool progress exceeds 16 KiB"
            raise ValueError(msg)
        json.loads(progress)
        return await asyncio.to_thread(self._report_progress, job_id, progress, lease_token)

    async def cancellation_requested(self, job_id: str) -> bool:
        """Check for a persisted cancellation request from the worker."""
        return await asyncio.to_thread(self._cancellation_requested, job_id)

    async def renew_lease(self, job_id: str, lease_token: str, *, lease_ms: int) -> bool:
        """Refresh an active lease using the database clock."""
        if not lease_token or lease_ms <= 0:
            msg = "A worker lease requires a nonempty token and a positive duration"
            raise ValueError(msg)
        return await asyncio.to_thread(self._renew_lease, job_id, lease_token, lease_ms)

    async def mark_worker_lost(self, job_id: str) -> bool:
        """Mark a legacy, unleased job failed after confirming its worker stopped.

        Args:
            job_id: ID of the running job with an unknown outcome.

        Returns:
            Whether a running job was transitioned to failed.
        """
        return await self.finish(job_id, "failed", _WORKER_LOST)

    @abstractmethod
    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None: ...

    @abstractmethod
    def _claim(
        self, names: tuple[str, ...], lease_token: str | None, lease_ms: int
    ) -> BackgroundToolJob | None: ...

    @abstractmethod
    def _finish(
        self, job_id: str, status: TerminalStatus, output: str, lease_token: str | None
    ) -> bool: ...

    @abstractmethod
    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]: ...

    @abstractmethod
    def _status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None: ...

    @abstractmethod
    def _cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None: ...

    @abstractmethod
    def _report_progress(self, job_id: str, progress: str, lease_token: str | None) -> bool: ...

    @abstractmethod
    def _renew_lease(self, job_id: str, lease_token: str, lease_ms: int) -> bool: ...

    @abstractmethod
    def _cancellation_requested(self, job_id: str) -> bool: ...


class SQLiteBackgroundToolBackend(_ThreadedBackend):
    """Persist submitted jobs and terminal results in a local SQLite file.

    This experimental backend supports a single host with a shared local file.
    A claimed job whose worker dies is not automatically replayed: an external
    side effect may already have happened. Reconcile it explicitly.

    Args:
        path: File path shared by the runner and its worker.
    """

    def __init__(self, path: Path) -> None:
        """Configure the database; defer filesystem access to the first operation."""
        self._path = path
        self._schema_ready = False
        self._schema_lock = Lock()

    def _ensure_schema(self, db: sqlite3.Connection) -> None:
        with self._schema_lock:
            if self._schema_ready:
                return
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    """CREATE TABLE IF NOT EXISTS background_jobs (
                        id TEXT PRIMARY KEY,
                        thread_id TEXT NOT NULL,
                        call_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        args TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued',
                        output TEXT
                    )"""
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS background_jobs_thread "
                    "ON background_jobs(thread_id, status)"
                )
                cols = db.execute("PRAGMA table_info(background_jobs)")
                if not any(row["name"] == "progress" for row in cols):
                    db.execute("ALTER TABLE background_jobs ADD COLUMN progress TEXT")
                existing_columns = db.execute("PRAGMA table_info(background_jobs)")
                if not any(row["name"] == "supports_running_cancel" for row in existing_columns):
                    db.execute(
                        "ALTER TABLE background_jobs ADD COLUMN supports_running_cancel "
                        "INTEGER NOT NULL DEFAULT 0"
                    )
                columns = {row["name"] for row in db.execute("PRAGMA table_info(background_jobs)")}
                if "lease_token" not in columns:
                    db.execute("ALTER TABLE background_jobs ADD COLUMN lease_token TEXT")
                    db.execute("ALTER TABLE background_jobs ADD COLUMN lease_until REAL")
                db.execute(
                    "CREATE INDEX IF NOT EXISTS background_jobs_lease "
                    "ON background_jobs(lease_until) "
                    "WHERE status IN ('running', 'cancel_requested')"
                )
            self._schema_ready = True

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        try:
            self._ensure_schema(db)
        except sqlite3.Error:
            db.close()
            raise
        return db

    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO background_jobs "
                "(id, thread_id, call_id, name, args, supports_running_cancel) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                (job.id, thread_id, call_id, job.name, job.args_json, job.supports_running_cancel),
            )
            row = db.execute(
                "SELECT name, args, thread_id, call_id, supports_running_cancel "
                "FROM background_jobs WHERE id = ?",
                (job.id,),
            )
            if tuple(row.fetchone()) != (
                job.name,
                job.args_json,
                thread_id,
                call_id,
                job.supports_running_cancel,
            ):
                msg = "Replayed background tool call has different arguments"
                raise ValueError(msg)

    def _claim(
        self, names: tuple[str, ...], lease_token: str | None, lease_ms: int
    ) -> BackgroundToolJob | None:
        if not names:
            return None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._expire(db)
            row = db.execute(
                "SELECT id, name, args, supports_running_cancel FROM background_jobs "
                "WHERE status = 'queued' "
                "AND name IN (SELECT value FROM json_each(?)) ORDER BY rowid LIMIT 1",
                (json.dumps(names),),
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE background_jobs SET status = 'running', lease_token = ?, "
                "lease_until = CASE WHEN ? IS NOT NULL "
                "THEN (julianday('now') - 2440587.5) * 86400000 + ? END WHERE id = ?",
                (lease_token, lease_token, lease_ms, row["id"]),
            )
            return BackgroundToolJob(
                row["id"], row["name"], row["args"], bool(row["supports_running_cancel"])
            )

    def _finish(
        self, job_id: str, status: TerminalStatus, output: str, lease_token: str | None
    ) -> bool:
        with closing(self._connect()) as db, db:
            result = db.execute(
                "UPDATE background_jobs SET status = ?, output = ? "
                "WHERE id = ? AND (status = 'cancel_requested' OR "
                "(status = 'running' AND ? <> 'cancelled')) AND lease_token IS ? "
                "AND (lease_token IS NULL OR "
                "lease_until > (julianday('now') - 2440587.5) * 86400000)",
                (status, output, job_id, status, lease_token),
            )
            return result.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        with closing(self._connect()) as db, db:
            self._expire(db, thread_id)
            rows = db.execute(
                "SELECT id, call_id, name, status, output FROM background_jobs "
                "WHERE thread_id = ? AND status IN ('succeeded', 'failed', 'cancelled') "
                "ORDER BY rowid",
                (thread_id,),
            )
            return [
                _result(row["id"], row["call_id"], row["name"], row["status"], row["output"])
                for row in rows
                if row["id"] not in seen
            ]

    @staticmethod
    def _read_status(
        db: sqlite3.Connection, thread_id: str, job_id: str
    ) -> BackgroundToolSnapshot | None:
        row = db.execute(
            "SELECT id, name, status, progress, output, supports_running_cancel "
            "FROM background_jobs WHERE id = ? AND thread_id = ?",
            (job_id, thread_id),
        ).fetchone()
        if row is None:
            return None
        return _snapshot(*row[:5], supports_running_cancel=bool(row[5]))

    def _status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        with closing(self._connect()) as db, db:
            self._expire(db, thread_id)
            return self._read_status(db, thread_id, job_id)

    def _cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE background_jobs
                SET output = CASE WHEN status = 'queued' THEN ? ELSE output END,
                    status = CASE WHEN status = 'queued' THEN 'cancelled'
                                  ELSE 'cancel_requested' END
                WHERE id = ? AND thread_id = ? AND
                      (status = 'queued' OR
                       (status = 'running' AND supports_running_cancel = 1))""",
                (_CANCELLED_IN_QUEUE, job_id, thread_id),
            )
            return _cancellation_snapshot(self._read_status(db, thread_id, job_id))

    def _report_progress(self, job_id: str, progress: str, lease_token: str | None) -> bool:
        with closing(self._connect()) as db, db:
            return (
                db.execute(
                    "UPDATE background_jobs SET progress = ? "
                    "WHERE id = ? AND status = 'running' AND lease_token IS ? "
                    "AND (lease_token IS NULL OR "
                    "lease_until > (julianday('now') - 2440587.5) * 86400000)",
                    (progress, job_id, lease_token),
                ).rowcount
                == 1
            )

    @staticmethod
    def _expire(db: sqlite3.Connection, thread_id: str | None = None) -> None:
        db.execute(
            "UPDATE background_jobs SET status = 'failed', output = ? "
            "WHERE status IN ('running', 'cancel_requested') "
            "AND lease_until <= (julianday('now') - 2440587.5) * 86400000 "
            "AND thread_id = COALESCE(?, thread_id)",
            (_WORKER_LOST, thread_id),
        )

    def _renew_lease(self, job_id: str, lease_token: str, lease_ms: int) -> bool:
        with closing(self._connect()) as db, db:
            return (
                db.execute(
                    "UPDATE background_jobs "
                    "SET lease_until = MAX(lease_until, "
                    "(julianday('now') - 2440587.5) * 86400000 + ?) "
                    "WHERE id = ? AND lease_token = ? "
                    "AND status IN ('running', 'cancel_requested') "
                    "AND lease_until > (julianday('now') - 2440587.5) * 86400000",
                    (lease_ms, job_id, lease_token),
                ).rowcount
                == 1
            )

    def _cancellation_requested(self, job_id: str) -> bool:
        with closing(self._connect()) as db:
            return (
                db.execute(
                    "SELECT 1 FROM background_jobs WHERE id = ? AND status = 'cancel_requested'",
                    (job_id,),
                ).fetchone()
                is not None
            )


class _PostgresCursor(Protocol):
    rowcount: int

    def fetchone(self) -> tuple[Any, ...] | None: ...

    def __iter__(self) -> Iterator[tuple[Any, ...]]: ...


class _PostgresConnection(Protocol):
    def execute(self, query: str, params: Sequence[Any] | None = None, /) -> _PostgresCursor: ...

    def transaction(self) -> AbstractContextManager[Any]: ...


class _PostgresPool(Protocol):
    def connection(self) -> AbstractContextManager[_PostgresConnection]: ...


class PostgresBackgroundToolBackend(_ThreadedBackend):
    """Store jobs in PostgreSQL using short transactions and row-level claiming.

    Args:
        pool: An open synchronous psycopg connection pool using tuple rows.
        namespace: Isolates independent queues and threads in the same table.
    """

    def __init__(self, pool: _PostgresPool, *, namespace: str = "default") -> None:
        """Configure the pool; initialize storage lazily."""
        self._pool = pool
        self._namespace = namespace
        self._schema_ready = False
        self._schema_lock = Lock()

    def _initialize(self) -> None:
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._pool.connection() as conn, conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (3528748781879301034,))
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS langchain_background_jobs (
                        seq BIGSERIAL NOT NULL,
                        namespace TEXT NOT NULL,
                        id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        call_id TEXT NOT NULL,
                        name TEXT NOT NULL,
                        args TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued',
                        output TEXT,
                        PRIMARY KEY (namespace, id)
                    )"""
                )
                conn.execute(
                    "ALTER TABLE langchain_background_jobs ADD COLUMN IF NOT EXISTS progress TEXT, "
                    "ADD COLUMN IF NOT EXISTS supports_running_cancel BOOLEAN "
                    "NOT NULL DEFAULT FALSE, ADD COLUMN IF NOT EXISTS lease_token TEXT, "
                    "ADD COLUMN IF NOT EXISTS lease_until TIMESTAMPTZ"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS langchain_background_jobs_lease "
                    "ON langchain_background_jobs(namespace, lease_until) "
                    "WHERE status IN ('running', 'cancel_requested')"
                )
                conn.execute(
                    """CREATE INDEX IF NOT EXISTS langchain_background_jobs_queue
                    ON langchain_background_jobs (namespace, name, seq)
                    WHERE status = 'queued'"""
                )
                conn.execute(
                    """CREATE INDEX IF NOT EXISTS langchain_background_jobs_terminal_v2
                    ON langchain_background_jobs (namespace, thread_id, seq)
                    WHERE status IN ('succeeded', 'failed', 'cancelled')"""
                )
            self._schema_ready = True

    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        self._initialize()
        fields = (thread_id, call_id, job.name, job.args_json, job.supports_running_cancel)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """INSERT INTO langchain_background_jobs
                (namespace, id, thread_id, call_id, name, args, supports_running_cancel)
                VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT(namespace, id) DO NOTHING""",
                (self._namespace, job.id, *fields),
            )
            row = conn.execute(
                "SELECT thread_id, call_id, name, args, supports_running_cancel "
                "FROM langchain_background_jobs "
                "WHERE namespace = %s AND id = %s",
                (self._namespace, job.id),
            ).fetchone()
            if row != fields:
                msg = "Replayed background tool call has different arguments"
                raise ValueError(msg)

    def _claim(
        self, names: tuple[str, ...], lease_token: str | None, lease_ms: int
    ) -> BackgroundToolJob | None:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            self._expire(conn)
            row = conn.execute(
                """WITH next_job AS (
                    SELECT id FROM langchain_background_jobs
                    WHERE namespace = %s AND status = 'queued' AND name = ANY(%s)
                    ORDER BY seq LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE langchain_background_jobs AS job SET status = 'running', lease_token = %s,
                    lease_until = CASE WHEN %s::text IS NOT NULL
                    THEN clock_timestamp() + %s * interval '1 millisecond' END
                FROM next_job WHERE job.namespace = %s AND job.id = next_job.id
                RETURNING job.id, job.name, job.args, job.supports_running_cancel""",
                (self._namespace, list(names), lease_token, lease_token, lease_ms, self._namespace),
            ).fetchone()
            return BackgroundToolJob(*row) if row is not None else None

    def _finish(
        self, job_id: str, status: TerminalStatus, output: str, lease_token: str | None
    ) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            cursor = conn.execute(
                "UPDATE langchain_background_jobs SET status = %s, output = %s "
                "WHERE namespace = %s AND id = %s AND "
                "(status = 'cancel_requested' OR (status = 'running' AND %s <> 'cancelled')) "
                "AND lease_token IS NOT DISTINCT FROM %s "
                "AND (lease_token IS NULL OR lease_until > clock_timestamp())",
                (status, output, self._namespace, job_id, status, lease_token),
            )
            return cursor.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            self._expire(conn, thread_id)
            rows = conn.execute(
                """SELECT id, call_id, name, status, output FROM langchain_background_jobs
                WHERE namespace = %s AND thread_id = %s
                  AND status IN ('succeeded', 'failed', 'cancelled')
                AND NOT (id = ANY(%s)) ORDER BY seq""",
                (self._namespace, thread_id, list(seen)),
            )
            return [_result(*row) for row in rows]

    def _read_status(
        self, conn: _PostgresConnection, thread_id: str, job_id: str
    ) -> BackgroundToolSnapshot | None:
        row = conn.execute(
            "SELECT id, name, status, progress, output, supports_running_cancel "
            "FROM langchain_background_jobs "
            "WHERE namespace = %s AND id = %s AND thread_id = %s",
            (self._namespace, job_id, thread_id),
        ).fetchone()
        if row is None:
            return None
        return _snapshot(*row[:5], supports_running_cancel=bool(row[5]))

    def _status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            self._expire(conn, thread_id)
            return self._read_status(conn, thread_id, job_id)

    def _cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """UPDATE langchain_background_jobs
                SET output = CASE WHEN status = 'queued' THEN %s ELSE output END,
                    status = CASE WHEN status = 'queued' THEN 'cancelled'
                                  ELSE 'cancel_requested' END
                WHERE namespace = %s AND id = %s AND thread_id = %s
                  AND (status = 'queued' OR (status = 'running' AND supports_running_cancel))""",
                (_CANCELLED_IN_QUEUE, self._namespace, job_id, thread_id),
            )
            return _cancellation_snapshot(self._read_status(conn, thread_id, job_id))

    def _report_progress(self, job_id: str, progress: str, lease_token: str | None) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            return (
                conn.execute(
                    "UPDATE langchain_background_jobs SET progress = %s "
                    "WHERE namespace = %s AND id = %s AND status = 'running' "
                    "AND lease_token IS NOT DISTINCT FROM %s "
                    "AND (lease_token IS NULL OR lease_until > clock_timestamp())",
                    (progress, self._namespace, job_id, lease_token),
                ).rowcount
                == 1
            )

    def _expire(self, conn: _PostgresConnection, thread_id: str | None = None) -> None:
        conn.execute(
            "UPDATE langchain_background_jobs SET status = 'failed', output = %s "
            "WHERE namespace = %s AND status IN ('running', 'cancel_requested') "
            "AND lease_until <= clock_timestamp() AND thread_id = COALESCE(%s, thread_id)",
            (_WORKER_LOST, self._namespace, thread_id),
        )

    def _renew_lease(self, job_id: str, lease_token: str, lease_ms: int) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            return (
                conn.execute(
                    "UPDATE langchain_background_jobs "
                    "SET lease_until = GREATEST(lease_until, "
                    "clock_timestamp() + %s * interval '1 millisecond') "
                    "WHERE namespace = %s AND id = %s AND lease_token = %s "
                    "AND status IN ('running', 'cancel_requested') "
                    "AND lease_until > clock_timestamp()",
                    (lease_ms, self._namespace, job_id, lease_token),
                ).rowcount
                == 1
            )

    def _cancellation_requested(self, job_id: str) -> bool:
        self._initialize()
        with self._pool.connection() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM langchain_background_jobs "
                    "WHERE namespace = %s AND id = %s AND status = 'cancel_requested'",
                    (self._namespace, job_id),
                ).fetchone()
                is not None
            )


_REDIS_SUBMIT = """
local previous = redis.call('HGET', KEYS[1], ARGV[1])
if previous then
    local old = cjson.decode(previous)
    local new = cjson.decode(ARGV[2])
    if old.thread ~= new.thread or old.call_id ~= new.call_id
        or old.name ~= new.name or old.args ~= new.args
        or (old.supports_running_cancel == true) ~= (new.supports_running_cancel == true) then
        return 0
    end
    return 1
end
local job = cjson.decode(ARGV[2])
job.seq = redis.call('INCR', KEYS[2])
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
redis.call('ZADD', KEYS[3], job.seq, ARGV[1])
return 1
"""

_REDIS_CLOCK = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
"""

_REDIS_CLAIM = (
    _REDIS_CLOCK
    + """
local selected, selected_key, score
for i = 3, #KEYS do
    local first = redis.call('ZRANGE', KEYS[i], 0, 0, 'WITHSCORES')
    if #first > 0 and (not score or tonumber(first[2]) < score) then
        selected, selected_key, score = first[1], KEYS[i], tonumber(first[2])
    end
end
if not selected then return false end
local job = cjson.decode(redis.call('HGET', KEYS[1], selected))
if job.status ~= 'queued' then return redis.error_reply('invalid background job queue state') end
job.status = 'running'
if ARGV[1] ~= '' then
    job.lease_token = ARGV[1]
    job.lease_until = now + tonumber(ARGV[2])
    redis.call('ZADD', KEYS[2], job.lease_until, selected)
end
redis.call('HSET', KEYS[1], selected, cjson.encode(job))
redis.call('ZREM', selected_key, selected)
return {selected, job.name, job.args, job.supports_running_cancel == true and '1' or '0'}
"""
)

_REDIS_FINISH = (
    _REDIS_CLOCK
    + """
local record = redis.call('HGET', KEYS[1], ARGV[1])
if not record then return 0 end
local job = cjson.decode(record)
if job.status ~= 'cancel_requested' and
    (job.status ~= 'running' or ARGV[2] == 'cancelled') then return 0 end
if ARGV[5] == 'expired' then
    if not job.lease_until or job.lease_until > now then return 0 end
elseif (job.lease_token or '') ~= ARGV[4] or
    (job.lease_until and job.lease_until <= now) then
    return 0
end
job.status, job.output = ARGV[2], ARGV[3]
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
redis.call('ZADD', KEYS[2], job.seq, ARGV[1])
redis.call('ZREM', KEYS[3], ARGV[1])
return 1
"""
)


_REDIS_CANCEL = """
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return false end
local job = cjson.decode(raw)
if job.thread ~= ARGV[2] then return false end
if job.status == 'queued' then
    job.status, job.output = 'cancelled', ARGV[3]
    redis.call('ZREM', KEYS[2], ARGV[1])
    redis.call('ZADD', KEYS[3], job.seq, ARGV[1])
elseif job.status == 'running' and job.supports_running_cancel == true then
    job.status = 'cancel_requested'
else
    return raw
end
local updated = cjson.encode(job)
redis.call('HSET', KEYS[1], ARGV[1], updated)
return updated
"""

_REDIS_PROGRESS = (
    _REDIS_CLOCK
    + """
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return 0 end
local job = cjson.decode(raw)
if job.status ~= 'running' or (job.lease_token or '') ~= ARGV[3] or
    (job.lease_until and job.lease_until <= now) then return 0 end
job.progress = ARGV[2]
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
return 1
"""
)


_REDIS_RENEW = (
    _REDIS_CLOCK
    + """
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return 0 end
local job = cjson.decode(raw)
if (job.status ~= 'running' and job.status ~= 'cancel_requested') or
    job.lease_token ~= ARGV[2] or job.lease_until <= now then return 0 end
job.lease_until = math.max(job.lease_until, now + tonumber(ARGV[3]))
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
redis.call('ZADD', KEYS[2], job.lease_until, ARGV[1])
return 1
"""
)

_REDIS_EXPIRED = (
    _REDIS_CLOCK
    + """
return redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now, 'LIMIT', 0, 128)
"""
)


class _RedisClient(Protocol):
    def eval(self, script: str, numkeys: int, *keys_and_args: str) -> object: ...

    def hget(self, name: str, key: str, /) -> object: ...

    def hmget(self, name: str, keys: list[str], /) -> object: ...

    def zrange(self, name: str, start: int, end: int, /) -> object: ...


class RedisBackgroundToolBackend(_ThreadedBackend):
    """Store jobs and results in Redis with atomic state transitions.

    Configure durable AOF and a no-eviction policy if Redis is the source of
    truth. This adapter stores results rather than relying on Pub/Sub or TTLs.

    Args:
        client: A synchronous redis-py client.
        namespace: Isolates independent queues and threads.
    """

    def __init__(self, client: _RedisClient, *, namespace: str = "default") -> None:
        """Configure Redis and place all queue keys in a common hash slot."""
        self._client = client
        digest = hashlib.sha256(namespace.encode()).hexdigest()
        self._prefix = f"langchain:background:{{{digest}}}:"
        self._jobs = f"{self._prefix}jobs"
        self._leases = f"{self._prefix}leases"

    def _queue(self, name: str) -> str:
        return f"{self._prefix}queue:{name}"

    def _results(self, thread_id: str) -> str:
        return f"{self._prefix}results:{thread_id}"

    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        data = json.dumps(
            {
                "thread": thread_id,
                "call_id": call_id,
                "name": job.name,
                "args": job.args_json,
                "supports_running_cancel": job.supports_running_cancel,
                "status": "queued",
            }
        )
        result = self._client.eval(
            _REDIS_SUBMIT,
            3,
            self._jobs,
            f"{self._prefix}sequence",
            self._queue(job.name),
            job.id,
            data,
        )
        if result != 1:
            msg = "Replayed background tool call has different arguments"
            raise ValueError(msg)

    def _claim(
        self, names: tuple[str, ...], lease_token: str | None, lease_ms: int
    ) -> BackgroundToolJob | None:
        self._reap_expired()
        keys = [self._jobs, self._leases, *(self._queue(name) for name in names)]
        row = cast(
            "list[bytes | str] | None",
            self._client.eval(_REDIS_CLAIM, len(keys), *keys, lease_token or "", str(lease_ms)),
        )
        if not row:
            return None
        job_id, name, args, flag = (v.decode() if isinstance(v, bytes) else v for v in row)
        return BackgroundToolJob(job_id, name, args, flag == "1")

    def _finish(
        self, job_id: str, status: TerminalStatus, output: str, lease_token: str | None
    ) -> bool:
        current = cast("bytes | str | None", self._client.hget(self._jobs, job_id))
        if current is None:
            return False
        return self._finish_in_thread(
            job_id, json.loads(current)["thread"], status, output, lease_token or ""
        )

    def _finish_in_thread(
        self,
        job_id: str,
        thread_id: str,
        status: TerminalStatus,
        output: str,
        lease_token: str = "",
        *,
        expired: bool = False,
    ) -> bool:
        return (
            self._client.eval(
                _REDIS_FINISH,
                3,
                self._jobs,
                self._results(thread_id),
                self._leases,
                job_id,
                status,
                output,
                lease_token,
                "expired" if expired else "normal",
            )
            == 1
        )

    def _reap_expired(self) -> None:
        ids = cast("list[bytes | str]", self._client.eval(_REDIS_EXPIRED, 1, self._leases))
        for data in ids:
            job_id = data.decode() if isinstance(data, bytes) else data
            row = self._read(job_id)
            if row:
                self._finish_in_thread(job_id, row["thread"], "failed", _WORKER_LOST, expired=True)

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        self._reap_expired()
        ids = cast("list[bytes | str]", self._client.zrange(self._results(thread_id), 0, -1))
        unread = [v.decode() if isinstance(v, bytes) else v for v in ids]
        unread = [v for v in unread if v not in seen]
        if not unread:
            return []
        rows = cast("list[bytes | str]", self._client.hmget(self._jobs, unread))
        return [
            _result(job_id, row["call_id"], row["name"], row["status"], row["output"])
            for job_id, row in zip(unread, (json.loads(data) for data in rows), strict=True)
        ]

    def _read(self, job_id: str) -> dict[str, Any] | None:
        raw = cast("bytes | str | None", self._client.hget(self._jobs, job_id))
        return cast("dict[str, Any]", json.loads(raw)) if raw is not None else None

    @staticmethod
    def _to_snapshot(job_id: str, row: dict[str, Any]) -> BackgroundToolSnapshot:
        return _snapshot(
            job_id,
            row["name"],
            row["status"],
            row.get("progress"),
            row.get("output"),
            supports_running_cancel=row.get("supports_running_cancel", False),
        )

    def _status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        row = self._read(job_id)
        if not row or row["thread"] != thread_id:
            return None
        if (
            row.get("lease_token")
            and row["status"] in {"running", "cancel_requested"}
            and self._finish_in_thread(job_id, thread_id, "failed", _WORKER_LOST, expired=True)
        ):
            row = self._read(job_id) or row
        return self._to_snapshot(job_id, row)

    def _cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        row = self._read(job_id)
        if not row or row["thread"] != thread_id:
            return None
        changed = cast(
            "bytes | str | None",
            self._client.eval(
                _REDIS_CANCEL,
                3,
                self._jobs,
                self._queue(row["name"]),
                self._results(thread_id),
                job_id,
                thread_id,
                _CANCELLED_IN_QUEUE,
            ),
        )
        return (
            _cancellation_snapshot(self._to_snapshot(job_id, json.loads(changed)))
            if changed is not None
            else None
        )

    def _report_progress(self, job_id: str, progress: str, lease_token: str | None) -> bool:
        return (
            self._client.eval(_REDIS_PROGRESS, 1, self._jobs, job_id, progress, lease_token or "")
            == 1
        )

    def _renew_lease(self, job_id: str, lease_token: str, lease_ms: int) -> bool:
        return (
            self._client.eval(
                _REDIS_RENEW, 2, self._jobs, self._leases, job_id, lease_token, str(lease_ms)
            )
            == 1
        )

    def _cancellation_requested(self, job_id: str) -> bool:
        row = self._read(job_id)
        return bool(row and row["status"] == "cancel_requested")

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

    async def claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        """Atomically claim the oldest available job for the registered names."""
        ...

    async def finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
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

    async def report_progress(self, job_id: str, progress: str) -> bool:
        """Replace a running job's progress using a bounded JSON snapshot."""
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

    async def claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        """Take ownership of one available job."""
        return await asyncio.to_thread(self._claim, names) if names else None

    async def finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        """Commit a terminal result for a running job."""
        if status not in ("succeeded", "failed", "cancelled"):
            msg = "Invalid terminal status"
            raise ValueError(msg)
        json.loads(output)
        return await asyncio.to_thread(self._finish, job_id, status, output)

    async def completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        """Read results that have not yet been committed to the thread checkpoint."""
        return await asyncio.to_thread(self._completed, thread_id, seen)

    async def status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Read the current thread-scoped job snapshot."""
        return await asyncio.to_thread(self._status, thread_id, job_id)

    async def cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Cancel queued work or request cooperative cancellation."""
        return await asyncio.to_thread(self._cancel, thread_id, job_id)

    async def report_progress(self, job_id: str, progress: str) -> bool:
        """Replace the current progress snapshot while the job is running."""
        if len(progress.encode()) > _MAX_PROGRESS_BYTES:
            msg = "Background tool progress exceeds 16 KiB"
            raise ValueError(msg)
        json.loads(progress)
        return await asyncio.to_thread(self._report_progress, job_id, progress)

    async def cancellation_requested(self, job_id: str) -> bool:
        """Check for a persisted cancellation request from the worker."""
        return await asyncio.to_thread(self._cancellation_requested, job_id)

    async def mark_worker_lost(self, job_id: str) -> bool:
        """Mark a job failed after confirming that its worker has stopped.

        Args:
            job_id: ID of the running job with an unknown outcome.

        Returns:
            Whether a running job was transitioned to failed.
        """
        return await self.finish(
            job_id, "failed", json.dumps({"error": "worker_lost_outcome_unknown"})
        )

    @abstractmethod
    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None: ...

    @abstractmethod
    def _claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None: ...

    @abstractmethod
    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool: ...

    @abstractmethod
    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]: ...

    @abstractmethod
    def _status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None: ...

    @abstractmethod
    def _cancel(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None: ...

    @abstractmethod
    def _report_progress(self, job_id: str, progress: str) -> bool: ...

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

    def _claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        if not names:
            return None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id, name, args, supports_running_cancel FROM background_jobs "
                "WHERE status = 'queued' "
                "AND name IN (SELECT value FROM json_each(?)) ORDER BY rowid LIMIT 1",
                (json.dumps(names),),
            ).fetchone()
            if row is None:
                return None
            db.execute("UPDATE background_jobs SET status = 'running' WHERE id = ?", (row["id"],))
            return BackgroundToolJob(
                row["id"], row["name"], row["args"], bool(row["supports_running_cancel"])
            )

    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        with closing(self._connect()) as db, db:
            result = db.execute(
                "UPDATE background_jobs SET status = ?, output = ? "
                "WHERE id = ? AND (status = 'cancel_requested' OR "
                "(status = 'running' AND ? <> 'cancelled'))",
                (status, output, job_id, status),
            )
            return result.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        with closing(self._connect()) as db:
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
        with closing(self._connect()) as db:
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

    def _report_progress(self, job_id: str, progress: str) -> bool:
        with closing(self._connect()) as db, db:
            return (
                db.execute(
                    "UPDATE background_jobs SET progress = ? WHERE id = ? AND status = 'running'",
                    (progress, job_id),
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
                    "NOT NULL DEFAULT FALSE"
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

    def _claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            row = conn.execute(
                """WITH next_job AS (
                    SELECT id FROM langchain_background_jobs
                    WHERE namespace = %s AND status = 'queued' AND name = ANY(%s)
                    ORDER BY seq LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE langchain_background_jobs AS job SET status = 'running'
                FROM next_job WHERE job.namespace = %s AND job.id = next_job.id
                RETURNING job.id, job.name, job.args, job.supports_running_cancel""",
                (self._namespace, list(names), self._namespace),
            ).fetchone()
            return BackgroundToolJob(*row) if row is not None else None

    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            cursor = conn.execute(
                "UPDATE langchain_background_jobs SET status = %s, output = %s "
                "WHERE namespace = %s AND id = %s AND "
                "(status = 'cancel_requested' OR (status = 'running' AND %s <> 'cancelled'))",
                (status, output, self._namespace, job_id, status),
            )
            return cursor.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        self._initialize()
        with self._pool.connection() as conn:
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
        with self._pool.connection() as conn:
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

    def _report_progress(self, job_id: str, progress: str) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            return (
                conn.execute(
                    "UPDATE langchain_background_jobs SET progress = %s "
                    "WHERE namespace = %s AND id = %s AND status = 'running'",
                    (progress, self._namespace, job_id),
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

_REDIS_CLAIM = """
local selected, selected_key, score
for i = 2, #KEYS do
    local first = redis.call('ZRANGE', KEYS[i], 0, 0, 'WITHSCORES')
    if #first > 0 and (not score or tonumber(first[2]) < score) then
        selected, selected_key, score = first[1], KEYS[i], tonumber(first[2])
    end
end
if not selected then return false end
local job = cjson.decode(redis.call('HGET', KEYS[1], selected))
if job.status ~= 'queued' then return redis.error_reply('invalid background job queue state') end
job.status = 'running'
redis.call('HSET', KEYS[1], selected, cjson.encode(job))
redis.call('ZREM', selected_key, selected)
return {selected, job.name, job.args, job.supports_running_cancel == true and '1' or '0'}
"""

_REDIS_FINISH = """
local record = redis.call('HGET', KEYS[1], ARGV[1])
if not record then return 0 end
local job = cjson.decode(record)
if job.status ~= 'cancel_requested' and
    (job.status ~= 'running' or ARGV[2] == 'cancelled') then return 0 end
job.status, job.output = ARGV[2], ARGV[3]
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
redis.call('ZADD', KEYS[2], job.seq, ARGV[1])
return 1
"""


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

_REDIS_PROGRESS = """
local raw = redis.call('HGET', KEYS[1], ARGV[1])
if not raw then return 0 end
local job = cjson.decode(raw)
if job.status ~= 'running' then return 0 end
job.progress = ARGV[2]
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
return 1
"""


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

    def _claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        keys = [self._jobs, *(self._queue(name) for name in names)]
        row = cast("list[bytes | str] | None", self._client.eval(_REDIS_CLAIM, len(keys), *keys))
        if not row:
            return None
        job_id, name, args, flag = (v.decode() if isinstance(v, bytes) else v for v in row)
        return BackgroundToolJob(job_id, name, args, flag == "1")

    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        current = cast("bytes | str | None", self._client.hget(self._jobs, job_id))
        if current is None:
            return False
        thread_id = json.loads(current)["thread"]
        return (
            self._client.eval(
                _REDIS_FINISH, 2, self._jobs, self._results(thread_id), job_id, status, output
            )
            == 1
        )

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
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
        return self._to_snapshot(job_id, row) if row and row["thread"] == thread_id else None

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

    def _report_progress(self, job_id: str, progress: str) -> bool:
        return self._client.eval(_REDIS_PROGRESS, 1, self._jobs, job_id, progress) == 1

    def _cancellation_requested(self, job_id: str) -> bool:
        row = self._read(job_id)
        return bool(row and row["status"] == "cancel_requested")

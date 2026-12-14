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
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, cast

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path


TerminalStatus = Literal["succeeded", "failed"]


@dataclass(frozen=True)
class BackgroundToolJob:
    """A tool invocation identified by a stable, application-supplied key."""

    id: str
    name: str
    args_json: str


class BackgroundToolResult(TypedDict):
    """A terminal event delivered to the originating agent thread."""

    type: Literal["background_tool_result"]
    job_id: str
    tool_call_id: str
    tool: str
    status: TerminalStatus
    output: Any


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
        if status not in ("succeeded", "failed"):
            msg = "Invalid terminal status"
            raise ValueError(msg)
        json.loads(output)
        return await asyncio.to_thread(self._finish, job_id, status, output)

    async def completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        """Read results that have not yet been committed to the thread checkpoint."""
        return await asyncio.to_thread(self._completed, thread_id, seen)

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
                "INSERT INTO background_jobs (id, thread_id, call_id, name, args) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                (job.id, thread_id, call_id, job.name, job.args_json),
            )
            row = db.execute(
                "SELECT name, args, thread_id, call_id FROM background_jobs WHERE id = ?", (job.id,)
            )
            if tuple(row.fetchone()) != (job.name, job.args_json, thread_id, call_id):
                msg = "Replayed background tool call has different arguments"
                raise ValueError(msg)

    def _claim(self, names: tuple[str, ...]) -> BackgroundToolJob | None:
        if not names:
            return None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id, name, args FROM background_jobs WHERE status = 'queued' "
                "AND name IN (SELECT value FROM json_each(?)) ORDER BY rowid LIMIT 1",
                (json.dumps(names),),
            ).fetchone()
            if row is None:
                return None
            db.execute("UPDATE background_jobs SET status = 'running' WHERE id = ?", (row["id"],))
            return BackgroundToolJob(row["id"], row["name"], row["args"])

    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        with closing(self._connect()) as db, db:
            result = db.execute(
                "UPDATE background_jobs SET status = ?, output = ? "
                "WHERE id = ? AND status = 'running'",
                (status, output, job_id),
            )
            return result.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, call_id, name, status, output FROM background_jobs "
                "WHERE thread_id = ? AND status IN ('succeeded', 'failed') ORDER BY rowid",
                (thread_id,),
            )
            return [
                _result(row["id"], row["call_id"], row["name"], row["status"], row["output"])
                for row in rows
                if row["id"] not in seen
            ]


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
                    """CREATE INDEX IF NOT EXISTS langchain_background_jobs_queue
                    ON langchain_background_jobs (namespace, name, seq)
                    WHERE status = 'queued'"""
                )
                conn.execute(
                    """CREATE INDEX IF NOT EXISTS langchain_background_jobs_results
                    ON langchain_background_jobs (namespace, thread_id, seq)
                    WHERE status IN ('succeeded', 'failed')"""
                )
            self._schema_ready = True

    def _submit(self, job: BackgroundToolJob, thread_id: str, call_id: str) -> None:
        self._initialize()
        fields = (thread_id, call_id, job.name, job.args_json)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                """INSERT INTO langchain_background_jobs
                (namespace, id, thread_id, call_id, name, args)
                VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT(namespace, id) DO NOTHING""",
                (self._namespace, job.id, *fields),
            )
            row = conn.execute(
                "SELECT thread_id, call_id, name, args FROM langchain_background_jobs "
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
                RETURNING job.id, job.name, job.args""",
                (self._namespace, list(names), self._namespace),
            ).fetchone()
            return BackgroundToolJob(*row) if row is not None else None

    def _finish(self, job_id: str, status: TerminalStatus, output: str) -> bool:
        self._initialize()
        with self._pool.connection() as conn, conn.transaction():
            cursor = conn.execute(
                "UPDATE langchain_background_jobs SET status = %s, output = %s "
                "WHERE namespace = %s AND id = %s AND status = 'running'",
                (status, output, self._namespace, job_id),
            )
            return cursor.rowcount == 1

    def _completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        self._initialize()
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT id, call_id, name, status, output FROM langchain_background_jobs
                WHERE namespace = %s AND thread_id = %s AND status IN ('succeeded', 'failed')
                AND NOT (id = ANY(%s)) ORDER BY seq""",
                (self._namespace, thread_id, list(seen)),
            )
            return [_result(*row) for row in rows]


_REDIS_SUBMIT = """
local previous = redis.call('HGET', KEYS[1], ARGV[1])
if previous then
    local old = cjson.decode(previous)
    local new = cjson.decode(ARGV[2])
    if old.thread ~= new.thread or old.call_id ~= new.call_id
        or old.name ~= new.name or old.args ~= new.args then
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
return {selected, job.name, job.args}
"""

_REDIS_FINISH = """
local record = redis.call('HGET', KEYS[1], ARGV[1])
if not record then return 0 end
local job = cjson.decode(record)
if job.status ~= 'running' then return 0 end
job.status, job.output = ARGV[2], ARGV[3]
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(job))
redis.call('ZADD', KEYS[2], job.seq, ARGV[1])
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
        return BackgroundToolJob(*(v.decode() if isinstance(v, bytes) else v for v in row))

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

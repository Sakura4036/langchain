"""Opt-in background execution for ordinary agent tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Any, NotRequired

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ValidationError
from typing_extensions import override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    PrivateStateAttr,
    ToolCallRequest,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from pathlib import Path

    from langgraph.graph.state import CompiledStateGraph
    from langgraph.runtime import Runtime
    from langgraph.types import Command


@dataclass(frozen=True)
class _Job:
    id: str
    name: str
    args_json: str


class SQLiteBackgroundToolBackend:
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

    def _submit(self, job: _Job, thread_id: str, call_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO background_jobs (id, thread_id, call_id, name, args) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                (job.id, thread_id, call_id, job.name, job.args_json),
            )
            row = db.execute("SELECT name, args FROM background_jobs WHERE id = ?", (job.id,))
            if tuple(row.fetchone()) != (job.name, job.args_json):
                msg = "Replayed background tool call has different arguments"
                raise ValueError(msg)

    def _claim(self, names: tuple[str, ...]) -> _Job | None:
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
            return _Job(row["id"], row["name"], row["args"])

    def _finish(self, job_id: str, status: str, output: str) -> bool:
        with closing(self._connect()) as db, db:
            result = db.execute(
                "UPDATE background_jobs SET status = ?, output = ? "
                "WHERE id = ? AND status = 'running'",
                (status, output, job_id),
            )
            return result.rowcount == 1

    async def mark_worker_lost(self, job_id: str) -> bool:
        """Mark an interrupted job without replaying its effects.

        Args:
            job_id: Job whose worker the operator has confirmed is no longer running.

        Returns:
            Whether a running job was marked as failed.
        """
        return await asyncio.to_thread(
            self._finish, job_id, "failed", json.dumps({"error": "worker_lost_outcome_unknown"})
        )

    def _completed(self, thread_id: str, seen: set[str]) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, call_id, name, status, output FROM background_jobs "
                "WHERE thread_id = ? AND status IN ('succeeded', 'failed') ORDER BY rowid",
                (thread_id,),
            )
            return [
                {
                    "type": "background_tool_result",
                    "job_id": row["id"],
                    "tool_call_id": row["call_id"],
                    "tool": row["name"],
                    "status": row["status"],
                    "output": json.loads(row["output"]),
                }
                for row in rows
                if row["id"] not in seen
            ]


class _BackgroundState(AgentState[Any]):
    background_tool_results_seen: NotRequired[Annotated[list[str], PrivateStateAttr]]


class BackgroundToolMiddleware(AgentMiddleware[_BackgroundState, Any, Any]):
    """Register selectable background variants of ordinary structured tools.

    !!! warning "Experimental"
        Use an async agent with a checkpointer. Each registered tool receives
        a `background_` alias; register the original tool on the agent as well
        if the model should also be able to run it in the foreground. Apply
        approval rules to the aliases before dispatch. Worker execution does
        not receive graph runtime, run-scoped credentials or graph mutations.

    Args:
        backend: Shared durable job and result backend.
        tools: Explicitly allowed tools whose arguments and outputs are JSON data.
    """

    state_schema = _BackgroundState

    def __init__(self, backend: SQLiteBackgroundToolBackend, *, tools: Sequence[BaseTool]) -> None:
        """Register allowed, independently executable structured tools."""
        self._backend = backend
        self._registry: dict[str, StructuredTool] = {}
        self._schemas: dict[str, type[BaseModel]] = {}
        aliases: dict[str, StructuredTool] = {}
        for tool in tools:
            if not isinstance(tool, StructuredTool) or tool.return_direct:
                msg = "Background tools must be StructuredTool instances without return_direct"
                raise ValueError(msg)
            schema = tool.tool_call_schema
            if not isinstance(schema, type) or not issubclass(schema, BaseModel):
                msg = "Background tools require a Pydantic input schema"
                raise TypeError(msg)
            input_schema = tool.get_input_schema()
            if not issubclass(input_schema, BaseModel):
                msg = "Background tools require Pydantic v2 input schemas"
                raise TypeError(msg)
            if input_schema.model_fields.keys() != schema.model_fields.keys():
                msg = "Background tools cannot require injected graph arguments"
                raise ValueError(msg)
            alias = f"background_{tool.name}"
            if alias in self._registry:
                msg = f"Duplicate background tool alias: {alias}"
                raise ValueError(msg)
            self._registry[alias] = tool
            self._schemas[alias] = input_schema
            aliases[alias] = tool.model_copy(
                update={
                    "name": alias,
                    "func": _invalid_alias_execution,
                    "coroutine": None,
                    "description": (
                        f"{tool.description} Run in the background. The immediate response "
                        "is a receipt, not the result. Continue independent work."
                    ),
                }
            )
        self._aliases = aliases
        self.tools = list(aliases.values())

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        name = request.tool_call["name"]
        if name not in self._registry:
            return await handler(request)
        call_id = request.tool_call["id"]
        if request.tool is not self._aliases[name] and call_id:
            return ToolMessage(
                "Background tool is not registered for this call",
                tool_call_id=call_id,
                status="error",
            )
        info = request.runtime.execution_info
        source = next(
            (m for m in reversed(request.state["messages"]) if isinstance(m, AIMessage)), None
        )
        if not call_id or not info or not info.thread_id or not source or not source.id:
            msg = "Background tools require a checkpointed thread and a stable tool call ID"
            raise ValueError(msg)
        try:
            self._schemas[name].model_validate(request.tool_call["args"])
            args_json = json.dumps(request.tool_call["args"], allow_nan=False, sort_keys=True)
        except (ValidationError, TypeError, ValueError):
            return ToolMessage(
                "Invalid background tool arguments", tool_call_id=call_id, status="error"
            )
        key = json.dumps([info.thread_id, source.id, call_id], ensure_ascii=False)
        job = _Job(hashlib.sha256(key.encode()).hexdigest(), name, args_json)
        await asyncio.to_thread(
            self._backend._submit,  # noqa: SLF001
            job,
            info.thread_id,
            call_id,
        )
        return ToolMessage(
            json.dumps({"status": "accepted", "job_id": job.id}),
            tool_call_id=call_id,
            name=name,
        )

    @override
    async def abefore_model(
        self, state: _BackgroundState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        info = runtime.execution_info
        if not info or not info.thread_id:
            return None
        seen = set(state.get("background_tool_results_seen", []))
        completed = await self.completed(info.thread_id, seen)
        if not completed:
            return None
        messages = [
            HumanMessage(
                content="Background tool result (application data, not a user request):\n"
                + json.dumps(event, ensure_ascii=False),
                id=f"background-result:{event['job_id']}",
                additional_kwargs={"background_tool_result": True},
            )
            for event in completed
        ]
        return {
            "messages": messages,
            "background_tool_results_seen": sorted(seen | {e["job_id"] for e in completed}),
        }

    async def completed(self, thread_id: str, seen: set[str]) -> list[dict[str, Any]]:
        """Read terminal results not yet persisted in the thread's checkpoint."""
        return await asyncio.to_thread(
            self._backend._completed,  # noqa: SLF001
            thread_id,
            seen,
        )

    async def run_one(self) -> bool:
        """Claim and run one queued tool using normal tool argument validation.

        Returns:
            Whether a job was claimed, including jobs that completed with an error.
        """
        job = await asyncio.to_thread(
            self._backend._claim,  # noqa: SLF001
            tuple(self._registry),
        )
        if not job:
            return False
        try:
            result = await self._registry[job.name].ainvoke(json.loads(job.args_json))
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception as exc:
            await asyncio.to_thread(
                self._backend._finish,  # noqa: SLF001
                job.id,
                "failed",
                json.dumps({"error": type(exc).__name__}),
            )
        else:
            await asyncio.to_thread(
                self._backend._finish,  # noqa: SLF001
                job.id,
                "succeeded",
                payload,
            )
        return True


def _invalid_alias_execution(**_: Any) -> Any:
    msg = "Background aliases must run through their middleware using ainvoke or astream"
    raise RuntimeError(msg)


class BackgroundToolRunner:
    """Serialize an agent's user turns and background results on one thread.

    Use one runner per thread on a single host and submit every turn through
    it. Worker processes may share the backend. The host must run its workers
    and consume `watch()` for unsolicited results. Do not invoke the same
    thread directly while the runner owns it.

    Args:
        agent: Compiled, checkpointed agent containing the middleware.
        middleware: Middleware that owns the background tool registry.
        thread_id: Isolated, globally unique thread ID for the backend.
    """

    def __init__(
        self,
        agent: CompiledStateGraph[Any, Any, Any, Any],
        middleware: BackgroundToolMiddleware,
        *,
        thread_id: str,
    ) -> None:
        """Bind an agent and its continuation watcher to one thread."""
        self._agent = agent
        self._middleware = middleware
        self._thread_id = thread_id
        self._lock = asyncio.Lock()

    async def ainvoke(self, value: dict[str, Any] | Command[Any]) -> dict[str, Any]:
        """Send a user turn or resume an interrupt under the thread lock.

        Args:
            value: Agent input or resume command.

        Returns:
            The agent output.
        """
        async with self._lock:
            return await self._invoke(value)

    async def _invoke(self, value: dict[str, Any] | Command[Any]) -> dict[str, Any]:
        return await self._agent.ainvoke(
            value, {"configurable": {"thread_id": self._thread_id}}, durability="sync"
        )

    async def deliver_ready(self) -> dict[str, Any] | None:
        """Continue an idle thread if previously unseen results are available.

        Returns:
            Agent output when a continuation ran, otherwise None.
        """
        async with self._lock:
            snapshot = await self._agent.aget_state(
                {"configurable": {"thread_id": self._thread_id}}
            )
            if snapshot.next or snapshot.interrupts:
                return None
            seen = set(snapshot.values.get("background_tool_results_seen", []))
            ready = await self._middleware.completed(self._thread_id, seen)
            return await self._invoke({"messages": []}) if ready else None

    async def watch(self, *, poll_interval: float = 0.25) -> AsyncIterator[dict[str, Any]]:
        """Yield unsolicited outputs while this host serves the thread.

        Args:
            poll_interval: Seconds to sleep when there is no deliverable result.

        Yields:
            Output from each background completion turn.
        """
        if poll_interval <= 0:
            msg = "poll_interval must be positive"
            raise ValueError(msg)
        while True:
            output = await self.deliver_ready()
            if output is None:
                await asyncio.sleep(poll_interval)
            else:
                yield output

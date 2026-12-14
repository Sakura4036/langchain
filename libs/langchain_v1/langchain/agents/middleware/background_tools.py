"""Opt-in background execution for ordinary agent tools."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING, Annotated, Any, NotRequired
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.prebuilt import ToolRuntime  # noqa: TC002 - required by tool schema reflection
from pydantic import BaseModel, ValidationError
from typing_extensions import override

from langchain.agents.middleware.background_tool_backends import (
    DEFAULT_LEASE_MS,
    BackgroundToolBackend,
    BackgroundToolJob,
    BackgroundToolResult,
    BackgroundToolSnapshot,
    SQLiteBackgroundToolBackend,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    PrivateStateAttr,
    ToolCallRequest,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from langgraph.graph.state import CompiledStateGraph
    from langgraph.runtime import Runtime
    from langgraph.types import Command


logger = logging.getLogger(__name__)


__all__ = [
    "BackgroundToolCancelledError",
    "BackgroundToolContext",
    "BackgroundToolMiddleware",
    "BackgroundToolRunner",
    "SQLiteBackgroundToolBackend",
    "get_background_tool_context",
]


class BackgroundToolCancelledError(Exception):
    """A background tool observed a cancellation request and stopped."""


class BackgroundToolContext:
    """Worker-side access to bounded progress and cooperative cancellation."""

    def __init__(
        self, job_id: str, backend: BackgroundToolBackend, *, lease_token: str | None = None
    ) -> None:
        """Bind operations to the job this worker claimed."""
        self.job_id = job_id
        self._backend = backend
        self._lease_token = lease_token

    async def report_progress(self, progress: Any) -> bool:
        """Persist the latest JSON snapshot, at most 16 KiB of UTF-8.

        Args:
            progress: Application-defined JSON, such as a stage and partial result.

        Returns:
            Whether the snapshot was stored for a still-running job.
        """
        return await self._backend.report_progress(
            self.job_id,
            json.dumps(progress, ensure_ascii=False, allow_nan=False),
            lease_token=self._lease_token,
        )

    async def raise_if_cancelled(self) -> None:
        """Stop at a cooperative boundary if cancellation has been requested."""
        if await self._backend.cancellation_requested(self.job_id):
            msg = "Background tool cancellation requested"
            raise BackgroundToolCancelledError(msg)


_current_background_tool: ContextVar[BackgroundToolContext | None] = ContextVar(
    "current_background_tool", default=None
)


def get_background_tool_context() -> BackgroundToolContext | None:
    """Return this worker job's controls, or None outside a supported job."""
    return _current_background_tool.get()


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
        cooperative_cancel_tools: Names of registered tools that can stop cooperatively.
        allow_agent_cancel: Expose cancellation to the agent.
            Keep disabled if cancellation must be performed by the user-facing application.
    """

    state_schema = _BackgroundState

    def __init__(
        self,
        backend: BackgroundToolBackend,
        *,
        tools: Sequence[BaseTool],
        allow_agent_cancel: bool = False,
        cooperative_cancel_tools: Sequence[str] = (),
        lease_ms: int = DEFAULT_LEASE_MS,
    ) -> None:
        """Register allowed, independently executable structured tools."""
        if lease_ms <= 0:
            msg = "Worker lease duration must be positive"
            raise ValueError(msg)
        self._lease_ms = lease_ms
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
        self._cooperative = frozenset(f"background_{name}" for name in cooperative_cancel_tools)
        if unknown := self._cooperative.difference(self._registry):
            msg = f"Unknown cooperative cancellation tools: {sorted(unknown)}"
            raise ValueError(msg)
        self.tools.append(
            StructuredTool.from_function(
                coroutine=self._status_tool,
                name="background_tool_status",
                description="Check a background job in the current thread by ID.",
            )
        )
        if allow_agent_cancel:
            self.tools.append(
                StructuredTool.from_function(
                    coroutine=self._cancel_tool,
                    name="cancel_background_tool",
                    description=(
                        "When asked to stop a job, request its cancellation by ID. "
                        "A running job may still be stopping."
                    ),
                )
            )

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
        job = BackgroundToolJob(
            hashlib.sha256(key.encode()).hexdigest(),
            name,
            args_json,
            supports_running_cancel=name in self._cooperative,
        )
        await self._backend.submit(job, info.thread_id, call_id)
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

    async def completed(self, thread_id: str, seen: set[str]) -> list[BackgroundToolResult]:
        """Read terminal results not yet persisted in the thread's checkpoint."""
        return await self._backend.completed(thread_id, seen)

    async def run_one(self) -> bool:
        """Claim and run one queued tool using normal tool argument validation.

        Returns:
            Whether a job was claimed, including jobs that completed with an error.
        """
        lease_token = uuid4().hex
        claimed = asyncio.create_task(
            self._backend.claim(
                tuple(self._registry), lease_token=lease_token, lease_ms=self._lease_ms
            )
        )
        try:
            job = await asyncio.shield(claimed)
        except asyncio.CancelledError:
            # The storage thread can commit the claim after our await is cancelled.
            with suppress(Exception):
                job = await asyncio.wait_for(asyncio.shield(claimed), timeout=1)
                if job:
                    await self._record_worker_lost(job.id, lease_token)
            raise
        if not job:
            return False
        heartbeat = asyncio.create_task(self._renew_while_running(job.id, lease_token))
        context = BackgroundToolContext(job.id, self._backend, lease_token=lease_token)
        token = _current_background_tool.set(context)
        try:
            try:
                await context.raise_if_cancelled()
                result = await self._registry[job.name].ainvoke(json.loads(job.args_json))
                payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
            except BackgroundToolCancelledError:
                if not await self._backend.finish(
                    job.id, "cancelled", '{"reason":"worker_confirmed"}', lease_token=lease_token
                ):
                    await self._backend.finish(
                        job.id,
                        "failed",
                        '{"error":"unconfirmed_cancellation"}',
                        lease_token=lease_token,
                    )
            except Exception as exc:
                await self._backend.finish(
                    job.id,
                    "failed",
                    json.dumps({"error": type(exc).__name__}),
                    lease_token=lease_token,
                )
            else:
                await self._backend.finish(job.id, "succeeded", payload, lease_token=lease_token)
        except asyncio.CancelledError:
            await self._record_worker_lost(job.id, lease_token)
            raise
        finally:
            _current_background_tool.reset(token)
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
        return True

    async def _record_worker_lost(self, job_id: str, lease_token: str) -> None:
        try:
            await asyncio.wait_for(
                self._backend.finish(
                    job_id,
                    "failed",
                    '{"error":"worker_lost_outcome_unknown"}',
                    lease_token=lease_token,
                ),
                timeout=1,
            )
        except Exception:
            # A subsequent reader or worker will settle the expired lease.
            logger.warning("Background worker cleanup failed; will recover after lease expiry")

    async def _renew_while_running(self, job_id: str, lease_token: str) -> None:
        while True:
            await asyncio.sleep(self._lease_ms / 3000)
            try:
                if not await self._backend.renew_lease(
                    job_id, lease_token, lease_ms=self._lease_ms
                ):
                    return
            except Exception:
                # Fenced writes cannot succeed once the database lease expires.
                logger.warning("Could not refresh background worker lease")

    async def job_status(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Look up a job scoped to a trusted, authenticated thread identifier."""
        return await self._backend.status(thread_id, job_id)

    async def cancel_job(self, thread_id: str, job_id: str) -> BackgroundToolSnapshot | None:
        """Cancel or request cancellation for a job in the authenticated thread."""
        return await self._backend.cancel(thread_id, job_id)

    @staticmethod
    def _current_thread(runtime: ToolRuntime[Any, Any]) -> str:
        info = runtime.execution_info
        if not info or not info.thread_id:
            msg = "Background tool controls require a checkpointed thread"
            raise ValueError(msg)
        return info.thread_id

    async def _status_tool(self, job_id: str, runtime: ToolRuntime[Any, Any]) -> str:
        result = await self.job_status(self._current_thread(runtime), job_id)
        return json.dumps(
            result if result is not None else {"status": "not_found"}, ensure_ascii=False
        )

    async def _cancel_tool(self, job_id: str, runtime: ToolRuntime[Any, Any]) -> str:
        result = await self.cancel_job(self._current_thread(runtime), job_id)
        return json.dumps(
            result if result is not None else {"status": "not_found"}, ensure_ascii=False
        )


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
        self._parked: set[str] = set()

    async def ainvoke(self, value: dict[str, Any] | Command[Any]) -> dict[str, Any]:
        """Send a user turn or resume an interrupt under the thread lock.

        Args:
            value: Agent input or resume command.

        Returns:
            The agent output.
        """
        async with self._lock:
            output = await self._invoke(value)
            self._parked.clear()
            return output

    async def _invoke(self, value: dict[str, Any] | Command[Any]) -> dict[str, Any]:
        return await self._agent.ainvoke(
            value, {"configurable": {"thread_id": self._thread_id}}, durability="sync"
        )

    async def job_status(self, job_id: str) -> BackgroundToolSnapshot | None:
        """Return current job state without acquiring the runner's turn lock."""
        return await self._middleware.job_status(self._thread_id, job_id)

    async def cancel_job(self, job_id: str) -> BackgroundToolSnapshot | None:
        """Cancel or request cancellation without stopping the entire agent turn."""
        return await self._middleware.cancel_job(self._thread_id, job_id)

    async def deliver_ready(self, *, retry: bool = False) -> dict[str, Any] | None:
        """Continue an idle thread if previously unseen results are available.

        Args:
            retry: Allow another attempt at previously blocked results.

        Returns:
            Agent output only when the checkpoint consumed a pending result.
        """
        async with self._lock:
            config = {"configurable": {"thread_id": self._thread_id}}
            snapshot = await self._agent.aget_state(config)
            if snapshot.next or snapshot.interrupts:
                return None
            seen = set(snapshot.values.get("background_tool_results_seen", []))
            self._parked.difference_update(seen)
            if retry:
                self._parked.clear()
            ready = await self._middleware.completed(self._thread_id, seen | self._parked)
            if not ready:
                return None
            attempted = {event["job_id"] for event in ready}
            output = await self._invoke({"messages": []})
            latest = await self._agent.aget_state(config)
            delivered = attempted.intersection(
                latest.values.get("background_tool_results_seen", [])
            )
            self._parked.update(attempted - delivered)
            return output if delivered else None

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

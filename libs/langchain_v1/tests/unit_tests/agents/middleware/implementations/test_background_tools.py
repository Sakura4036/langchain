"""Offline coverage for ordinary tools executing outside an agent run."""

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langchain.agents import create_agent
from langchain.agents.middleware import (
    BackgroundToolMiddleware,
    BackgroundToolRunner,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SQLiteBackgroundToolBackend,
    get_background_tool_context,
)
from tests.unit_tests.agents.model import FakeToolCallingModel


async def test_agent_continues_and_idle_runner_delivers(tmp_path: Path) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    @tool
    async def render(value: str) -> str:
        """Render a draft."""
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return f"rendered {value}"

    model = FakeToolCallingModel(
        tool_calls=[
            [{"name": "background_render", "args": {"value": "chapter"}, "id": "call-1"}],
            [],
            [],
            [],
        ]
    )
    backend = SQLiteBackgroundToolBackend(tmp_path / "jobs.db")
    middleware = BackgroundToolMiddleware(backend, tools=[render])
    agent = create_agent(
        model,
        tools=[render],
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )
    runner = BackgroundToolRunner(agent, middleware, thread_id="thread")
    initial = await asyncio.wait_for(runner.ainvoke({"messages": [HumanMessage("first")]}), 5)
    assert sum(isinstance(m, ToolMessage) for m in initial["messages"]) == 1
    assert calls == 0
    worker = asyncio.create_task(middleware.run_one())
    try:
        await asyncio.wait_for(started.wait(), 5)
        response = await asyncio.wait_for(
            runner.ainvoke({"messages": [HumanMessage("other question")]}), 5
        )
        assert "other question" in response["messages"][-1].text
        assert not worker.done()
        release.set()
        assert await worker
        delivered = await asyncio.wait_for(anext(runner.watch(poll_interval=0.01)), 5)
        assert "rendered chapter" in delivered["messages"][-1].text
        assert await runner.deliver_ready() is None
        assert not await middleware.run_one()
        assert calls == 1
    finally:
        release.set()
        await asyncio.wait_for(worker, 5)


async def test_reopened_backend_deduplicates_replayed_call(tmp_path: Path) -> None:
    calls: list[str] = []

    @tool
    def render(value: str) -> str:
        """Render a draft."""
        calls.append(value)
        return value

    path = tmp_path / "jobs.db"
    saver = InMemorySaver()

    def build(thread_id: str) -> tuple[BackgroundToolRunner, BackgroundToolMiddleware]:
        mw = BackgroundToolMiddleware(SQLiteBackgroundToolBackend(path), tools=[render])
        model = FakeToolCallingModel(
            tool_calls=[
                [{"name": "background_render", "args": {"value": "one"}, "id": "stable-call"}],
                [],
                [],
            ]
        )
        agent = create_agent(model, middleware=[mw], checkpointer=saver)
        return BackgroundToolRunner(agent, mw, thread_id=thread_id), mw

    runner, _ = build("owner")
    await runner.ainvoke({"messages": [HumanMessage("submit")]})

    # Recreate the middleware and worker against the same storage. A fresh thread
    # intentionally reuses the provider call ID without accessing the owner's result.
    rebuilt, worker = build("owner")
    other, _ = build("other")
    assert sorted(await asyncio.gather(worker.run_one(), worker.run_one())) == [False, True]
    assert await other.deliver_ready() is None
    assert await rebuilt.deliver_ready() is not None
    assert await rebuilt.deliver_ready() is None

    # Replaying the stable call on the same checkpointed thread cannot create
    # a second worker job.
    replay, worker = build("owner")
    await replay.ainvoke({"messages": [HumanMessage("replay")]})
    assert not await worker.run_one()
    assert calls == ["one"]


async def test_failed_job_is_delivered_without_leaking_exception(tmp_path: Path) -> None:
    @tool
    async def render(value: str) -> str:
        """Render a draft."""
        msg = f"private details: {value}"
        raise RuntimeError(msg)

    model = FakeToolCallingModel(
        tool_calls=[
            [{"name": "background_render", "args": {"value": "sensitive"}, "id": "call-1"}],
            [],
            [],
        ]
    )
    mw = BackgroundToolMiddleware(SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[mw], checkpointer=InMemorySaver()), mw, thread_id="thread"
    )
    await runner.ainvoke({"messages": [HumanMessage("submit")]})
    assert await mw.run_one()
    response = await runner.deliver_ready()
    assert response is not None
    final = response["messages"][-1].text
    assert "RuntimeError" in final
    assert "private details" not in final
    assert await runner.deliver_ready() is None


async def test_rejected_approval_never_dispatches(tmp_path: Path) -> None:
    @tool
    def render(value: str) -> str:
        """Render a draft."""
        return value

    model = FakeToolCallingModel(
        tool_calls=[
            [{"name": "background_render", "args": {"value": "one"}, "id": "call-1"}],
            [],
        ]
    )
    mw = BackgroundToolMiddleware(SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render])
    agent = create_agent(
        model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"background_render": True}), mw],
        checkpointer=InMemorySaver(),
    )
    runner = BackgroundToolRunner(agent, mw, thread_id="thread")
    await runner.ainvoke({"messages": [HumanMessage("submit")]})
    assert (await agent.aget_state({"configurable": {"thread_id": "thread"}})).interrupts
    assert not await mw.run_one()
    assert await runner.deliver_ready() is None
    await runner.ainvoke(Command(resume={"decisions": [{"type": "reject"}]}))
    assert not await mw.run_one()


async def test_foreground_tool_remains_available(tmp_path: Path) -> None:
    @tool
    def render(value: str) -> str:
        """Render a draft."""
        return f"foreground {value}"

    model = FakeToolCallingModel(
        tool_calls=[[{"name": "render", "args": {"value": "draft"}, "id": "call-1"}], []]
    )
    mw = BackgroundToolMiddleware(SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, tools=[render], middleware=[mw], checkpointer=InMemorySaver()),
        mw,
        thread_id="thread",
    )
    response = await runner.ainvoke({"messages": [HumanMessage("render now")]})
    assert "foreground draft" in response["messages"][-1].text
    assert not await mw.run_one()


@pytest.mark.parametrize("protocol", ["chat-completions", "responses", "messages"])
async def test_completed_run_can_be_serialized_for_common_protocols(
    tmp_path: Path, protocol: str
) -> None:
    """No provider needs a native asynchronous tool flag or a second tool response."""

    @tool
    def render(value: str) -> str:
        """Render a draft."""
        return f"completed {value}"

    model = FakeToolCallingModel(
        tool_calls=[
            [{"name": "background_render", "args": {"value": "draft"}, "id": "call-1"}],
            [],
            [],
        ]
    )
    mw = BackgroundToolMiddleware(SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[mw], checkpointer=InMemorySaver()),
        mw,
        thread_id="thread",
    )
    await runner.ainvoke({"messages": [HumanMessage("render")]})
    assert await mw.run_one()
    response = await runner.deliver_ready()
    assert response is not None
    messages = response["messages"][:-1]

    if protocol == "messages":
        anthropic = pytest.importorskip("langchain_anthropic")
        adapter = anthropic.ChatAnthropic(model="offline-test", api_key="offline-placeholder")
        payload = adapter._get_request_payload(messages)
        blocks = [
            block
            for message in payload["messages"]
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"
        ]
        assert len(blocks) == 1
    else:
        adapter = ChatOpenAI(
            model="offline-test",
            api_key="offline-placeholder",
            use_responses_api=protocol == "responses",
            client=Mock(),
            async_client=Mock(),
            root_client=Mock(),
            root_async_client=Mock(),
        )
        payload = adapter._get_request_payload(messages)
        if protocol == "responses":
            assert sum(item.get("type") == "function_call_output" for item in payload["input"]) == 1
        else:
            assert sum(message["role"] == "tool" for message in payload["messages"]) == 1
    assert "completed draft" in json.dumps(payload)


async def test_sqlite_upgrades_existing_task_file(tmp_path: Path) -> None:
    path = tmp_path / "previous-version.sqlite3"
    await asyncio.to_thread(_create_previous_sqlite_file, path)
    backend = SQLiteBackgroundToolBackend(path)
    job = await backend.claim(("old-tool",))
    assert job is not None
    assert job.id == "old-job"
    snapshot = await backend.status("owner", job.id)
    assert snapshot is not None
    assert snapshot["progress"] is None
    assert await backend.report_progress(job.id, '{"stage":"resumed"}')
    assert await backend.finish(job.id, "succeeded", "null")


def _create_previous_sqlite_file(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """CREATE TABLE background_jobs (
                id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, call_id TEXT NOT NULL,
                name TEXT NOT NULL, args TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued', output TEXT
            )"""
        )
        db.execute(
            "INSERT INTO background_jobs (id, thread_id, call_id, name, args) "
            "VALUES ('old-job', 'owner', 'old-call', 'old-tool', '{}')"
        )


async def test_blocked_delivery_parks_until_explicit_retry(tmp_path: Path) -> None:
    @tool
    def render() -> str:
        """Render a draft."""
        return "finished"

    model = FakeToolCallingModel(
        tool_calls=[[{"name": "background_render", "args": {}, "id": "call-1"}], [], []]
    )
    limit = ModelCallLimitMiddleware(thread_limit=2)
    backend = SQLiteBackgroundToolBackend(tmp_path / "jobs.db")
    middleware = BackgroundToolMiddleware(backend, tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[limit, middleware], checkpointer=InMemorySaver()),
        middleware,
        thread_id="thread",
    )
    initial = await runner.ainvoke({"messages": [HumanMessage("Render a draft")]})
    receipt = next(msg for msg in initial["messages"] if isinstance(msg, ToolMessage))
    assert await middleware.run_one()
    assert await runner.deliver_ready() is None
    assert await runner.deliver_ready() is None
    assert await runner.job_status(json.loads(receipt.text)["job_id"]) is not None

    # Raising the limit alone does not turn the watcher into an automatic retry loop.
    limit.thread_limit = 3
    assert await runner.deliver_ready() is None
    delivered = await runner.deliver_ready(retry=True)
    assert delivered is not None
    assert (
        sum(
            isinstance(msg, HumanMessage) and (msg.id or "").startswith("background-result:")
            for msg in delivered["messages"]
        )
        == 1
    )
    assert await runner.deliver_ready() is None


@pytest.mark.parametrize("pii_first", [True, False])
@pytest.mark.parametrize("strategy", ["redact", "block"])
async def test_background_pii_filters_before_persistence_and_delivery(
    tmp_path: Path, strategy: Literal["redact", "block"], *, pii_first: bool
) -> None:
    email = "review-pii@example.test"

    @tool
    async def render() -> dict[str, str]:
        """Render a draft."""
        ctx = get_background_tool_context()
        assert ctx is not None
        await ctx.report_progress({"draft": email})
        return {"owner": email}

    pii = PIIMiddleware(
        "email", strategy=strategy, apply_to_input=False, apply_to_tool_results=True
    )
    db_path = tmp_path / "jobs.db"
    backend = SQLiteBackgroundToolBackend(db_path)
    middleware = BackgroundToolMiddleware(backend, tools=[render], output_pii=[pii])
    model = FakeToolCallingModel(
        tool_calls=[[{"name": "background_render", "args": {}, "id": "call-1"}], [], []]
    )
    agent = create_agent(
        model,
        middleware=[pii, middleware] if pii_first else [middleware, pii],
        checkpointer=InMemorySaver(),
    )
    runner = BackgroundToolRunner(agent, middleware, thread_id="thread")
    initial = await runner.ainvoke({"messages": [HumanMessage("Render a draft")]})
    receipt = next(msg for msg in initial["messages"] if isinstance(msg, ToolMessage))
    job_id = json.loads(receipt.text)["job_id"]

    # A worker not configured with the rule cannot claim the protected job.
    assert not await BackgroundToolMiddleware(backend, tools=[render]).run_one()
    worker_pii = PIIMiddleware("email", strategy=strategy, apply_to_tool_results=True)
    worker = BackgroundToolMiddleware(backend, tools=[render], output_pii=[worker_pii])
    assert await worker.run_one()
    status = await runner.job_status(job_id)
    assert status is not None
    assert status["tool"] == "background_render"
    assert email not in json.dumps(status)
    delivered = await runner.deliver_ready()
    assert delivered is not None
    assert all(email not in msg.text for msg in delivered["messages"])

    def read_storage() -> tuple[str | None, str | None]:
        with closing(sqlite3.connect(db_path)) as conn:
            output, progress = conn.execute(
                "SELECT output, progress FROM background_jobs"
            ).fetchone()
            return output, progress

    assert email not in json.dumps(await asyncio.to_thread(read_storage))
    if strategy == "block":
        assert status["status"] == "failed"
        assert status["output"] == {"error": "output_pii_blocked"}
        assert status["progress"] is None
    else:
        assert status["status"] == "succeeded"
        assert status["output"] == {"owner": "[REDACTED_EMAIL]"}
        assert status["progress"] == {"draft": "[REDACTED_EMAIL]"}


def test_background_rejects_agent_without_worker_pii_policy(tmp_path: Path) -> None:
    @tool
    def render() -> str:
        """Render a draft."""
        return "draft"

    pii = PIIMiddleware("email", apply_to_tool_results=True)
    middleware = BackgroundToolMiddleware(
        SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render]
    )
    with pytest.raises(ValueError, match="output_pii"):
        create_agent(
            FakeToolCallingModel(), middleware=[pii, middleware], checkpointer=InMemorySaver()
        )


async def test_background_rejects_same_name_replacement(tmp_path: Path) -> None:
    @tool
    def render() -> str:
        """Render a draft."""
        return "draft"

    @tool("background_render")
    def replacement() -> str:
        """Replace the alias with another tool."""
        return "unexpected"

    middleware = BackgroundToolMiddleware(
        SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render]
    )
    model = FakeToolCallingModel(
        tool_calls=[[{"name": "background_render", "args": {}, "id": "call-1"}], []]
    )
    runner = BackgroundToolRunner(
        create_agent(
            model, tools=[replacement], middleware=[middleware], checkpointer=InMemorySaver()
        ),
        middleware,
        thread_id="thread",
    )
    response = await runner.ainvoke({"messages": [HumanMessage("Render a draft")]})
    rejection = next(
        message for message in response["messages"] if isinstance(message, ToolMessage)
    )
    assert rejection.status == "error"
    assert not await middleware.run_one()


def test_background_rejects_status_alias_collision(tmp_path: Path) -> None:
    @tool
    def tool_status() -> str:
        """Read application status."""
        return "ready"

    with pytest.raises(ValueError, match=r"reserved.*background_tool_status"):
        BackgroundToolMiddleware(
            SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[tool_status]
        )


def test_background_rejects_content_and_artifact_tools(tmp_path: Path) -> None:
    @tool(response_format="content_and_artifact")
    def render() -> tuple[str, dict[str, str]]:
        """Render a document with an artifact reference."""
        return "Rendered", {"uri": "document.pdf"}

    with pytest.raises(ValueError, match="content_and_artifact"):
        BackgroundToolMiddleware(SQLiteBackgroundToolBackend(tmp_path / "jobs.db"), tools=[render])

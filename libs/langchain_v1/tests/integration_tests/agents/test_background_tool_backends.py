"""Run the same contract and agent flow against real background stores."""

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain.agents import create_agent
from langchain.agents.middleware import (
    BackgroundToolBackend,
    BackgroundToolJob,
    BackgroundToolMiddleware,
    BackgroundToolRunner,
    PostgresBackgroundToolBackend,
    RedisBackgroundToolBackend,
    SQLiteBackgroundToolBackend,
    get_background_tool_context,
)
from tests.unit_tests.agents.model import FakeToolCallingModel


@pytest.fixture(params=["sqlite", "postgres", "redis"])
def backend_pair(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[BackgroundToolBackend, BackgroundToolBackend]]:
    """Represent two independent backend instances sharing one durable store."""
    namespace = f"test-{uuid4().hex}"
    if request.param == "sqlite":
        path = tmp_path / "background.sqlite3"
        yield SQLiteBackgroundToolBackend(path), SQLiteBackgroundToolBackend(path)
    elif request.param == "postgres":
        dsn = os.getenv("LC_BACKGROUND_POSTGRES_DSN")
        if not dsn:
            pytest.skip("Set LC_BACKGROUND_POSTGRES_DSN to exercise PostgreSQL")
        psycopg_pool = pytest.importorskip("psycopg_pool")
        with (
            psycopg_pool.ConnectionPool(dsn, min_size=0, max_size=8) as first,
            psycopg_pool.ConnectionPool(dsn, min_size=0, max_size=8) as second,
        ):
            yield (
                PostgresBackgroundToolBackend(first, namespace=namespace),
                PostgresBackgroundToolBackend(second, namespace=namespace),
            )
    else:
        url = os.getenv("LC_BACKGROUND_REDIS_URL")
        if not url:
            pytest.skip("Set LC_BACKGROUND_REDIS_URL to exercise Redis")
        redis = pytest.importorskip("redis")
        with (
            redis.Redis.from_url(url) as first,
            redis.Redis.from_url(url, decode_responses=True) as second,
        ):
            yield (
                RedisBackgroundToolBackend(first, namespace=namespace),
                RedisBackgroundToolBackend(second, namespace=namespace),
            )


async def test_idempotent_submit_and_conflicting_replay(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    job = BackgroundToolJob("job", "render", '{"text":"海"}')
    await asyncio.gather(
        *(
            backend.submit(job, "thread", "provider-call")
            for backend in backend_pair
            for _ in range(6)
        )
    )
    with pytest.raises(ValueError, match="Replayed"):
        await second.submit(job, "another-thread", "provider-call")
    with pytest.raises(ValueError, match="Replayed"):
        await first.submit(BackgroundToolJob("job", "render", "{}"), "thread", "provider-call")
    claimed = await asyncio.gather(
        *(backend.claim(("render",)) for backend in backend_pair for _ in range(6))
    )
    assert [item for item in claimed if item is not None] == [job]


async def test_fifo_and_worker_name_filters(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    jobs = [BackgroundToolJob(str(i), name, "{}") for i, name in enumerate(["pdf", "image", "pdf"])]
    for job in jobs:
        await first.submit(job, "thread", job.id)
    assert await second.claim(()) is None
    assert await second.claim(("unknown",)) is None
    assert await second.claim(("image",)) == jobs[1]
    assert await first.claim(("pdf", "image")) == jobs[0]
    assert await second.claim(("image", "pdf")) == jobs[2]
    assert await first.claim(("pdf", "image")) is None


async def test_terminal_transition_and_result_scoping(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    a = BackgroundToolJob("a", "pdf", "{}")
    b = BackgroundToolJob("b", "pdf", "{}")
    await first.submit(a, "t1", "call-a")
    await first.submit(b, "t2", "call-b")
    assert not await second.finish(a.id, "succeeded", "null")
    assert await first.claim(("pdf",)) == a
    assert await second.completed("t1", set()) == []
    assert await second.claim(("pdf",)) == b

    with pytest.raises(json.JSONDecodeError):
        await first.finish(b.id, "failed", "not json")
    assert await second.finish(b.id, "failed", '{"error":"worker_lost_outcome_unknown"}')
    output = {"text": "雪", "large": 9007199254740993, "bytes_as_text": "\x00"}
    transitions = await asyncio.gather(
        first.finish(a.id, "succeeded", json.dumps(output)),
        second.finish(a.id, "succeeded", json.dumps(output)),
    )
    assert sorted(transitions) == [False, True]
    assert not await first.finish(a.id, "failed", "null")
    assert await first.completed("t1", set()) == [
        {
            "type": "background_tool_result",
            "job_id": "a",
            "tool_call_id": "call-a",
            "tool": "pdf",
            "status": "succeeded",
            "output": output,
        }
    ]
    assert await second.completed("t1", {"a"}) == []
    assert [row["job_id"] for row in await first.completed("t2", set())] == ["b"]
    assert await second.claim(("pdf",)) is None


async def test_agent_nonblocking_delivery_on_every_backend(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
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
    mw = BackgroundToolMiddleware(first, tools=[render])
    worker_mw = BackgroundToolMiddleware(second, tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[mw], checkpointer=InMemorySaver()), mw, thread_id="thread"
    )
    initial = await asyncio.wait_for(runner.ainvoke({"messages": [HumanMessage("first")]}), 5)
    assert sum(isinstance(m, ToolMessage) for m in initial["messages"]) == 1
    worker = asyncio.create_task(worker_mw.run_one())
    try:
        await asyncio.wait_for(started.wait(), 5)
        response = await asyncio.wait_for(
            runner.ainvoke({"messages": [HumanMessage("second message")]}), 5
        )
        assert "second message" in response["messages"][-1].text
        assert not worker.done()
        release.set()
        assert await worker
        outputs = runner.watch(poll_interval=0.01)
        try:
            delivered = await asyncio.wait_for(anext(outputs), 5)
        finally:
            await outputs.aclose()
        assert "rendered chapter" in delivered["messages"][-1].text
        assert await runner.deliver_ready() is None
        assert not await worker_mw.run_one()
        assert calls == 1
    finally:
        release.set()
        await asyncio.wait_for(worker, 5)


async def test_cancellation_and_progress_transitions(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    for job_id in ("queued", "running"):
        await first.submit(
            BackgroundToolJob(job_id, "render", "{}", supports_running_cancel=True),
            "owner",
            f"call-{job_id}",
        )

    assert await second.status("intruder", "queued") is None
    assert await second.cancel("intruder", "queued") is None
    snapshot = await second.cancel("owner", "queued")
    assert snapshot is not None
    assert snapshot["status"] == "cancelled"
    assert await first.cancel("owner", "queued") == snapshot
    claimed = await first.claim(("render",))
    assert claimed is not None
    assert claimed.id == "running"
    assert await second.claim(("render",)) is None

    assert not await first.finish("running", "cancelled", "null")
    assert await second.report_progress("running", '{"step":2,"partial_result":["雪"]}')
    with pytest.raises(ValueError, match="16 KiB"):
        await first.report_progress("running", json.dumps("雪" * 20_000))
    running = await first.status("owner", "running")
    assert running is not None
    assert running["progress"] == {"step": 2, "partial_result": ["雪"]}
    cancelling = await second.cancel("owner", "running")
    assert cancelling is not None
    assert cancelling["status"] == "cancel_requested"
    assert await first.cancellation_requested("running")
    assert not await first.report_progress("running", "{}")
    assert [r["job_id"] for r in await first.completed("owner", set())] == ["queued"]
    assert await first.finish("running", "cancelled", '{"reason":"worker_confirmed"}')
    assert not await second.finish("running", "succeeded", "null")
    assert {r["status"] for r in await first.completed("owner", set())} == {"cancelled"}


async def test_agent_status_and_worker_cooperative_stop(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    ready, release = asyncio.Event(), asyncio.Event()

    @tool
    async def render() -> str:
        """Render a draft."""
        context = get_background_tool_context()
        assert context is not None
        assert await context.report_progress({"stage": "extract", "partial_result": "preview"})
        ready.set()
        await release.wait()
        await context.raise_if_cancelled()
        return "final"

    model = FakeToolCallingModel(
        tool_calls=[
            [
                {
                    "name": "background_render",
                    "args": {},
                    "id": "launch",
                }
            ],
            [],
            [],
            [],
            [],
            [],
            [],
        ]
    )
    mw = BackgroundToolMiddleware(
        first, tools=[render], allow_agent_cancel=True, cooperative_cancel_tools=["render"]
    )
    worker_mw = BackgroundToolMiddleware(second, tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[mw], checkpointer=InMemorySaver()), mw, thread_id="owner"
    )
    initial = await runner.ainvoke({"messages": [HumanMessage("start")]})
    receipt = next(m for m in initial["messages"] if isinstance(m, ToolMessage))
    job_id = json.loads(receipt.text)["job_id"]
    assert model.tool_calls is not None
    model.tool_calls[2] = [
        {"name": "background_tool_status", "args": {"job_id": job_id}, "id": "read"}
    ]
    model.tool_calls[4] = [
        {"name": "cancel_background_tool", "args": {"job_id": job_id}, "id": "stop"}
    ]
    worker = asyncio.create_task(worker_mw.run_one())
    try:
        await asyncio.wait_for(ready.wait(), 5)
        output = await runner.ainvoke({"messages": [HumanMessage("status?")]})
        read = next(
            m for m in output["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "read"
        )
        assert json.loads(read.text)["progress"]["partial_result"] == "preview"
        output = await runner.ainvoke({"messages": [HumanMessage("cancel")]})
        stop = next(
            m for m in output["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "stop"
        )
        assert json.loads(stop.text)["status"] == "cancel_requested"
        assert not worker.done()
        release.set()
        assert await worker
        snapshot = await runner.job_status(job_id)
        assert snapshot is not None
        assert snapshot["status"] == "cancelled"
        assert snapshot["progress"] == {"stage": "extract", "partial_result": "preview"}
        assert await runner.deliver_ready() is not None
        assert await runner.deliver_ready() is None
    finally:
        release.set()
        await asyncio.wait_for(worker, 5)


async def test_completed_noncooperative_work_wins_without_false_cancellation(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    await first.submit(
        BackgroundToolJob("job", "render", "{}", supports_running_cancel=True), "owner", "call"
    )
    assert await first.claim(("render",)) is not None
    result = await second.cancel("owner", "job")
    assert result is not None
    assert result["status"] == "cancel_requested"
    assert await first.finish("job", "succeeded", '"actually finished"')
    snapshot = await second.cancel("owner", "job")
    assert snapshot is not None
    assert snapshot["status"] == "succeeded"
    assert snapshot["output"] == "actually finished"


async def test_queued_cancel_claim_race(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    for number in range(8):
        job_id = f"race-{number}"
        await first.submit(
            BackgroundToolJob(job_id, "render", "{}", supports_running_cancel=True), "owner", job_id
        )
        claimed, cancellation = await asyncio.gather(
            first.claim(("render",)), second.cancel("owner", job_id)
        )
        assert cancellation is not None
        if claimed is None:
            assert cancellation["status"] == "cancelled"
        else:
            assert claimed.id == job_id
            assert cancellation["status"] == "cancel_requested"
            assert await first.finish(job_id, "cancelled", "null")
        assert await second.claim(("render",)) is None


async def test_uncooperative_tool_keeps_running_and_status_stays_available(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    first, second = backend_pair
    started, release = asyncio.Event(), asyncio.Event()

    @tool
    async def render() -> str:
        """Render without reporting progress or checking cancellation."""
        started.set()
        await release.wait()
        return "finished"

    model = FakeToolCallingModel(
        tool_calls=[[{"name": "background_render", "args": {}, "id": "launch"}], [], []]
    )
    mw = BackgroundToolMiddleware(first, tools=[render])
    worker_mw = BackgroundToolMiddleware(second, tools=[render])
    runner = BackgroundToolRunner(
        create_agent(model, middleware=[mw], checkpointer=InMemorySaver()), mw, thread_id="owner"
    )
    initial = await runner.ainvoke({"messages": [HumanMessage("start")]})
    receipt = next(m for m in initial["messages"] if isinstance(m, ToolMessage))
    job_id = json.loads(receipt.text)["job_id"]
    queued = await runner.job_status(job_id)
    assert queued is not None
    assert queued["can_cancel"] is True
    worker = asyncio.create_task(worker_mw.run_one())
    try:
        await asyncio.wait_for(started.wait(), 5)
        rejected = await runner.cancel_job(job_id)
        assert rejected is not None
        assert rejected["cancel_outcome"] == "unsupported"
        assert rejected["status"] == "running"
        assert rejected["can_cancel"] is False
        snapshot = await runner.job_status(job_id)
        assert snapshot is not None
        assert snapshot["progress"] is None
        assert snapshot["status"] == "running"
        assert not await second.cancellation_requested(job_id)
        assert not worker.done()
        release.set()
        assert await worker
        completed = await runner.job_status(job_id)
        assert completed is not None
        assert completed["status"] == "succeeded"

        await first.submit(BackgroundToolJob("queued-only", "render", "{}"), "owner", "other")
        cancelled = await runner.cancel_job("queued-only")
        assert cancelled is not None
        assert cancelled["status"] == "cancelled"
        assert await second.claim(("render",)) is None
    finally:
        release.set()
        await asyncio.wait_for(worker, 5)


async def test_lease_expiry_keeps_unknown_outcome_and_fences_late_worker(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    writer, observer = backend_pair
    owner = uuid4().hex
    other = uuid4().hex
    job = BackgroundToolJob("leased", "render", "{}", supports_running_cancel=True)
    await writer.submit(job, "thread", "call")
    assert await writer.claim(("render",), lease_token=owner, lease_ms=300) == job
    assert not await observer.finish(job.id, "succeeded", '"wrong owner"')
    assert not await observer.report_progress(job.id, '"wrong owner"', lease_token=other)
    assert await writer.renew_lease(job.id, owner, lease_ms=300)
    snapshot = await observer.cancel("thread", job.id)
    assert snapshot is not None
    assert snapshot["status"] == "cancel_requested"
    await asyncio.sleep(0.4)
    wrote, terminal = await asyncio.gather(
        writer.finish(job.id, "succeeded", '"late"', lease_token=owner),
        observer.completed("thread", set()),
    )
    assert not wrote
    assert len(terminal) == 1
    assert terminal[0]["status"] == "failed"
    assert terminal[0]["output"] == {"error": "worker_lost_outcome_unknown"}
    assert await observer.claim(("render",)) is None
    assert not await writer.renew_lease(job.id, owner, lease_ms=300)


async def test_cancelled_worker_does_not_leave_running_job(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
) -> None:
    writer, observer = backend_pair
    started = asyncio.Event()

    @tool
    async def render() -> str:
        """Render a draft."""
        started.set()
        await asyncio.Event().wait()
        return "output"

    await writer.submit(BackgroundToolJob("leased", "background_render", "{}"), "thread", "call")
    worker = asyncio.create_task(BackgroundToolMiddleware(writer, tools=[render]).run_one())
    await asyncio.wait_for(started.wait(), 5)
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    terminal = await observer.completed("thread", set())
    assert len(terminal) == 1
    assert terminal[0]["status"] == "failed"
    assert terminal[0]["output"] == {"error": "worker_lost_outcome_unknown"}
    assert await observer.claim(("background_render",)) is None


async def test_worker_cancel_racing_committed_claim(
    backend_pair: tuple[BackgroundToolBackend, BackgroundToolBackend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer, observer = backend_pair
    committed, reply = asyncio.Event(), asyncio.Event()
    real_claim = writer.claim

    async def delayed_claim(
        names: tuple[str, ...], *, lease_token: str | None = None, lease_ms: int = 30_000
    ) -> BackgroundToolJob | None:
        job = await real_claim(names, lease_token=lease_token, lease_ms=lease_ms)
        committed.set()
        await reply.wait()
        return job

    monkeypatch.setattr(writer, "claim", delayed_claim)
    executed = False

    @tool
    async def render() -> str:
        """Render a draft."""
        nonlocal executed
        executed = True
        return "rendered"

    await writer.submit(BackgroundToolJob("leased", "background_render", "{}"), "thread", "call")
    worker = asyncio.create_task(BackgroundToolMiddleware(writer, tools=[render]).run_one())
    await asyncio.wait_for(committed.wait(), 5)
    worker.cancel()
    reply.set()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert not executed
    assert [event["output"] for event in await observer.completed("thread", set())] == [
        {"error": "worker_lost_outcome_unknown"}
    ]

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

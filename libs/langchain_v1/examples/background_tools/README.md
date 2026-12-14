# Background execution for ordinary tools

This experimental middleware lets one checkpointed agent delegate a regular
tool without making another model call in the worker. Register the tool with
the middleware to expose a `background_` variant. Register the original on
the agent too if the model should be able to choose between foreground and
background execution. Unregistered tools are unaffected.

```python
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (
    BackgroundToolMiddleware,
    BackgroundToolRunner,
    HumanInTheLoopMiddleware,
    SQLiteBackgroundToolBackend,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


@tool
def render(value: str) -> str:
    """Render a small fictional draft."""
    return f"Rendered {value}"


# Use the same file and tool registry in the worker and agent process.
middleware = BackgroundToolMiddleware(
    SQLiteBackgroundToolBackend(Path("jobs.sqlite3")),
    tools=[render],
)
agent = create_agent(
    model,  # Your chat-model instance.
    tools=[render],
    checkpointer=InMemorySaver(),  # Replace for process-restart recovery.
    middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"background_render": True}),
        middleware,
    ],
)
runner = BackgroundToolRunner(agent, middleware, thread_id="unique-thread-id")
```

- Submit user messages or approval responses with `await runner.ainvoke(...)`.
- Have a worker call `await middleware.run_one()` in its service loop. The
  callback runs in the worker; approval and argument validation happen before
  the job is written. Other preflight or permission middleware must be
  registered outside the background execution middleware so it sees the alias.
- Consume `runner.watch()` in the frontend service to send unsolicited
  follow-ups. The watcher starts an agent run from the latest idle checkpoint;
  while the agent is busy it consumes ready results at normal model boundaries.
  It does not interrupt pending approval or start a concurrent turn.
- The immediate answer is a normal tool receipt. The ultimate result is a
  separate application-data event in the same session, not another response
  to the same provider tool-call ID. There are no native async protocol flags.

## Scope and recovery

Run one runner per thread under one host and route all turns through it;
this version does not implement distributed thread ownership. Keep thread IDs
unique within the database and keep the worker tool registry compatible
across restarts. Use a persistent LangGraph checkpointer if both the runner
and the worker may restart. Queued jobs and terminal results live in SQLite;
the stable call key deduplicates enqueue and the checkpoint deduplicates
consumed terminal results. A worker crash after claim is ambiguous: the
operator may mark the job lost once the worker is confirmed stopped, but the
framework will not replay it automatically. Tools that make external writes
should still be idempotent. UI notification delivery is separate from
checkpoint consumption; reconnecting clients should reload the history.

The reference backend is for local use. It does not provide tenant
authorization, artifact storage, a retention policy, or a distributed worker
lease. Use trusted private storage, avoid secrets in args or outputs, and treat
tool output as data, not instructions. Native OpenAI and Anthropic async
protocol support is out of scope for this patch.

## Offline demo and acceptance

From `libs/langchain_v1`:

```bash
uv sync --frozen --group test --extra anthropic
uv run --no-sync pytest -q --disable-socket --allow-unix-socket \
  tests/unit_tests/agents/middleware/implementations/test_background_tools.py
```

The demo test holds a render tool open, finishes another user turn, then
releases the tool and observes an unsolicited result in the original session.
The protocol tests validate adapter payloads, not live model behavior.

To sanity-check recovery across four separate processes using an optional
SQLite checkpointer (no model API keys are needed):

```bash
directory=$(mktemp -d)
for phase in submit worker deliver verify; do
  uv run --no-sync --with langgraph-checkpoint-sqlite python \
    examples/background_tools/restart_smoke.py "$phase" "$directory" || break
done
```

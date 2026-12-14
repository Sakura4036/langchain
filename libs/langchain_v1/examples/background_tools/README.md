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
and the worker may restart. Queued jobs and terminal results live in the configured backend;
the stable call key deduplicates enqueue and the checkpoint deduplicates
consumed terminal results. A worker crash after claim is ambiguous: the
operator may mark the job lost once the worker is confirmed stopped, but the
framework will not replay it automatically. Tools that make external writes
should still be idempotent. UI notification delivery is separate from
checkpoint consumption; reconnecting clients should reload the history.

SQLite is the local reference. The backends do not provide tenant
authorization, artifact storage, a retention policy, or a distributed worker
lease. Use trusted private storage, avoid secrets in args or outputs, and treat
tool output as data, not instructions. Native OpenAI and Anthropic async
protocol support is out of scope for this patch.

## Choose a task backend

The `BackgroundToolBackend` protocol has four async methods: `submit`,
`claim`, `finish`, and `completed`. The middleware and runner do not branch by
backend type. The built-in adapters use synchronous clients in a thread, so
you do not need to add a driver when using SQLite.

- **SQLite:** use the configuration above with a local persistent file.
- **PostgreSQL:** install `psycopg[binary,pool]` and supply an open synchronous
  pool using tuple rows. A database role must be able to initialize the table
  and indexes. Claiming uses `FOR UPDATE SKIP LOCKED`; the tool does not run
  inside the SQL transaction.
- **Redis:** install `redis` and supply a synchronous UTF-8 client.
  An atomic Lua operation claims from the ordered queue for the worker's
  registered tools; another writes the result and its per-thread index.
  Configure AOF (for example `appendonly yes`, `appendfsync always` for the
  strongest local write persistence), `noeviction`, and a durable volume.
  Test your replication and failover policy separately; a different
  fsync policy can lose recent writes after a crash. Redis is the task/result
  store in this mode, not just a notification channel.

```python
import os

from psycopg_pool import ConnectionPool
from redis import Redis

from langchain.agents.middleware import (
    PostgresBackgroundToolBackend,
    RedisBackgroundToolBackend,
)

# Pick one and keep its pool/client open while the runner and workers use it.
pg_pool = ConnectionPool(os.environ["LC_BACKGROUND_POSTGRES_DSN"], min_size=0)
pg_backend = PostgresBackgroundToolBackend(pg_pool, namespace="example-app")

redis_client = Redis.from_url(os.environ["LC_BACKGROUND_REDIS_URL"])
redis_backend = RedisBackgroundToolBackend(redis_client, namespace="example-app")
```

Use the same namespace across the agent and worker. Changing backend or
namespace does not migrate old jobs. Keep the existing backend until its
queue drains, or perform an explicit migration. Multiple workers can claim
jobs, but the session runner still needs one owner per thread. The backend
is separate from the LangGraph checkpointer.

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

The same integration tests run against SQLite and live PostgreSQL and Redis:

```bash
export LC_BACKGROUND_POSTGRES_DSN='postgresql://user@127.0.0.1:5432/testdb'
export LC_BACKGROUND_REDIS_URL='redis://127.0.0.1:6379/0'
uv run --no-sync --with 'psycopg[binary,pool]' --with redis \
  pytest -q tests/integration_tests/agents/test_background_tool_backends.py
```

Use disposable test databases. To exercise backend-server restarts, repeat
the four-phase smoke test with `--backend postgres` or `--backend redis`,
using the same environment variable and temporary directory in every phase.
Add the matching driver using `uv run --with 'psycopg[binary,pool]'` or
`--with redis`. Restart only the disposable database after `submit` and after
`worker`, before advancing to the next phase.

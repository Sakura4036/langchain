# Background execution for ordinary tools

This experimental middleware lets one checkpointed agent delegate a regular
tool without making another model call in the worker. Register the tool with
the middleware to expose a `background_` variant. Register the original on
the agent too if the model should be able to choose between foreground and
background execution. Unregistered tools are unaffected.

Tools must return JSON content. Tools using `response_format="content_and_artifact"`
are rejected because worker execution would discard their artifacts. Return a
JSON artifact reference as content instead. The generated alias must not be
`background_tool_status`, which is reserved for job lookup; a tool named
`tool_status` must be renamed before registration.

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
  It does not interrupt pending approval or start a concurrent turn. A
  continuation only yields after a checkpoint records a pending result. If a
  middleware limit prevents delivery, that runner parks the blocked results.
  Use `runner.deliver_ready(retry=True)` to reattempt after clearing the blocker.
  A subsequent user turn also gives pending results a chance to be consumed.
  This in-memory park does not persist across runner restarts.
- The immediate answer is a normal tool receipt. The ultimate result is a
  separate application-data event in the same session, not another response
  to the same provider tool-call ID. There are no native async protocol flags.

## Check status, report progress, or stop a job

Use the `job_id` from the acceptance receipt. On the host,
`await runner.job_status(job_id)` and `await runner.cancel_job(job_id)` are
scoped to the runner's thread and do not wait on its turn lock. The agent can
use `background_tool_status(job_id)`. If the agent should also be able to
request cancellation, use `allow_agent_cancel=True` on the middleware. Apply a
human approval rule to `cancel_background_tool` if that operation requires it.
Job lifecycle and progress are part of the single `BackgroundToolBackend` interface.

Queued jobs can be cancelled atomically before a worker takes them. A tool
must opt in by name via `cooperative_cancel_tools` to allow cancellation after
claim. That capability is stored on each job. A running job that has not
opted in stays running and returns `cancel_outcome: "unsupported"` without
changing its progress or output. Use the status response's `can_cancel` flag
to decide whether to display a cancel button. A running opted-in job changes
to `cancel_requested` first, then to `cancelled` only when the worker confirms
that it stopped. If a tool cannot stop and actually
finishes, the real result wins. Cancellation never rolls back external effects.
Check cancellation periodically in long-lived async tools, and run cleanup
when the check raises. For a subprocess or an external job, request and
confirm a stop on that resource before using the cooperative stop.
Do not treat a cancellation request as proof that the tool stopped.

```python
from langchain.agents.middleware import get_background_tool_context
from langchain_core.tools import tool


@tool
async def summarize(chapters: list[str]) -> list[str]:
    """Collect a short preview of each chapter."""
    context = get_background_tool_context()
    previews = []
    for index, chapter in enumerate(chapters, start=1):
        if context is not None:
            await context.raise_if_cancelled()
        previews.append(chapter[:80])
        if context is not None:
            await context.report_progress({
                "stage": "summarizing",
                "completed": index,
                "total": len(chapters),
                "partial_result": previews[-1],
            })
    return previews


middleware = BackgroundToolMiddleware(
    backend,
    tools=[summarize],
    cooperative_cancel_tools=["summarize"],
)
```

The status response contains the job state, most recent progress snapshot
and separate terminal output. Progress is optional, limited to 16 KiB of JSON,
and only updated while running; it is not a stream of logs or a checkpoint
that restarts the tool at a line of code. For large outputs store an artifact
reference instead. Progress is read on demand, not appended to the dialogue
for every update. Use the application to authorize direct runner calls; a
job ID is not an authorization token.

## Protect background tool output

When an agent uses `PIIMiddleware(..., apply_to_tool_results=True)`, pass the
same ordered rules as `output_pii=[...]` on its `BackgroundToolMiddleware` and
configure identical rules on its workers. The agent rejects mismatched
configuration at creation. Workers without the matching rules cannot claim
the protected job. If no matching worker is available, it remains queued.

The worker applies the rules to JSON output and progress before storage, so
they are also applied before status lookups, checkpointing, and notification.
A blocked output becomes an error without the raw payload. Built-in rule
detectors and explicit regex patterns can be matched across processes; custom
detector callables are not supported here. Changing the rule set selects a
different queue and result scope, including when enabling PII on a queue that
already has unfiltered outputs. Drain or reconcile the prior scope before
changing policy; do not change policy during checkpoint replay.
Output rules do not sanitize submitted arguments, tool-owned logs, or external
artifacts.

## Scope and recovery

Run one runner per thread under one host and route all turns through it;
this version does not implement distributed thread ownership. Keep thread IDs
unique within the database and keep the worker tool registry compatible
across restarts. Use a persistent LangGraph checkpointer if both the runner
and the worker may restart. Queued jobs and terminal results live in the configured backend;
the stable call key deduplicates enqueue and the checkpoint deduplicates
consumed terminal results. Workers renew an expiring lease while executing.
If a worker disappears, the next reader or worker settles the expired job as
`failed` with `worker_lost_outcome_unknown`. Late results and progress cannot
overwrite that decision. Expiry does not prove the tool stopped, and jobs
with uncertain effects are never automatically replayed. Tools that make
external writes should still be idempotent. Use `lease_ms` to size the lease
above expected scheduler and database stalls. Legacy unleased jobs still
require an operator to confirm the old worker has stopped and mark them lost.
UI notification delivery is separate from checkpoint consumption; reconnecting
clients should reload the history.

SQLite is the local reference. The backends do not provide tenant
authorization, artifact storage, a retention policy, or distributed session
ownership. Use trusted private storage, avoid secrets in args or outputs, and treat
tool output as data, not instructions. Native OpenAI and Anthropic async
protocol support is out of scope for this patch.

## Choose a task backend

The `BackgroundToolBackend` protocol covers dispatch (`submit`, `claim`,
`finish`, `completed`) and job controls (`status`, `cancel`, `report_progress`,
`cancellation_requested`, `renew_lease`). Individual tools do not have to report progress
or support cancellation after claim. The middleware and runner do not branch by
backend type. Drain old workers and upgrade every worker serving a queue
together. Old workers do not enforce cancellation and lease fencing from this
release. The built-in adapters use synchronous clients in a thread, so you don’t
need to add a driver when using SQLite.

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

"""Exercise real process restart with durable queues and checkpoints."""

import argparse
import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from typing_extensions import override

from langchain.agents import create_agent
from langchain.agents.middleware import (
    BackgroundToolMiddleware,
    BackgroundToolRunner,
    SQLiteBackgroundToolBackend,
)


class _FixtureModel(GenericFakeChatModel):
    @override
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self


@tool
def render(value: str) -> str:
    """Render a fictional draft."""
    return f"rendered {value}"


def _require(message: str, *, condition: bool) -> None:
    if not condition:
        raise RuntimeError(message)


async def main(phase: str, directory: Path) -> None:
    """Run one restart phase using the same durable files."""
    backend = SQLiteBackgroundToolBackend(directory / "jobs.sqlite3")
    middleware = BackgroundToolMiddleware(backend, tools=[render])
    if phase == "worker":
        _require("No job survived the submit process", condition=await middleware.run_one())
        _require("A completed job was runnable twice", condition=not await middleware.run_one())
        print("worker: one job completed")
        return
    turns = (
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "example-call", "name": "background_render", "args": {"value": "draft"}}
                ],
            ),
            AIMessage(content="Accepted the render request."),
        ]
        if phase == "submit"
        else [AIMessage(content="Received the background delivery.")]
    )
    async with AsyncSqliteSaver.from_conn_string(str(directory / "state.sqlite3")) as saver:
        agent = create_agent(
            _FixtureModel(messages=iter(turns)), middleware=[middleware], checkpointer=saver
        )
        runner = BackgroundToolRunner(agent, middleware, thread_id="durable-example")
        if phase == "submit":
            output = await runner.ainvoke({"messages": [HumanMessage("Render in the background.")]})
            _require(
                "No receipt", condition=any(isinstance(m, ToolMessage) for m in output["messages"])
            )
            print("submit: accepted before any worker ran")
        elif phase == "deliver":
            output = await runner.deliver_ready()
            if output is None:
                msg = "No result survived the worker process"
                raise RuntimeError(msg)
            _require(
                "Expected one durable application event",
                condition=sum("rendered draft" in m.text for m in output["messages"]) == 1,
            )
            print("deliver: result reached the same session after restart")
        else:
            _require(
                "A checkpointed result was redelivered",
                condition=await runner.deliver_ready() is None,
            )
            _require("A completed job was runnable twice", condition=not await middleware.run_one())
            print("verify: no duplicate execution or result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["submit", "worker", "deliver", "verify"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.phase, args.directory))

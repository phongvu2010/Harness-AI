"""CLI entrypoint demonstrating HarnessBuilder.abuild and TokenDelta streaming."""

from __future__ import annotations

import asyncio
import os
import sys

from app.tools import delete_record, get_project_status
from harness.core.builder import HarnessBuilder
from harness.core.state import SessionState
from harness.tools.registry import ToolRegistry


async def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip() or "Check status for billing-api"

    registry = ToolRegistry()
    registry.register_many([get_project_status, delete_record])

    config_path = os.getenv("HARNESS_CONFIG_PATH", "configs/default.yaml")
    agent = await HarnessBuilder.from_yaml(config_path).abuild(
        tool_registry=registry,
        base_system_prompt="You are a helpful AI assistant powered by Harness AI.",
    )

    state = SessionState()
    next_input: str | None = prompt
    approve_pending: bool | None = None

    async with agent:
        while True:
            print("Assistant: ", end="", flush=True)
            streamed = False
            paused_for_approval = False

            async for event in agent.stream(
                user_input=next_input,
                state=state,
                approve_pending=approve_pending,
            ):
                if event.type == "token_delta":
                    print(event.content, end="", flush=True)
                    streamed = True
                elif event.type == "tool_start" and event.tool_call:
                    print(
                        f"\n[tool_start] {event.tool_call.name}({event.tool_call.arguments})"
                    )
                elif event.type == "tool_end" and event.tool_result:
                    print(f"[tool_end] {event.tool_result.output}")
                elif event.type == "approval_required" and event.tool_call:
                    print(
                        f"\n[approval_required] Tool '{event.tool_call.name}' "
                        f"with args {event.tool_call.arguments}"
                    )
                    answer = await asyncio.to_thread(
                        input, "Approve execution? [y/N]: "
                    )
                    next_input = None
                    approve_pending = answer.strip().lower() in {"y", "yes"}
                    paused_for_approval = True
                    break
                elif event.type == "final_answer":
                    if not streamed:
                        print(event.content, end="")
                    print()
                elif event.type == "error":
                    print(f"\nError: {event.content}")

            if not paused_for_approval:
                break


if __name__ == "__main__":
    asyncio.run(main())

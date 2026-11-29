"""Tests for InMemoryStore, ContextManager, and TraceLogger."""

from __future__ import annotations

import json
from pathlib import Path

from harness.core.context import ContextManager
from harness.core.models import Message, ModelResponse, Role, TokenUsage, ToolCall
from harness.core.state import SessionState
from harness.memory.base import EpisodeRecord
from harness.memory.in_memory import InMemoryStore
from harness.observability.tracer import TraceLogger


async def test_memory_store_ignores_unverified_episodes_and_persists_state() -> None:
    store = InMemoryStore()
    await store.add_episode(
        EpisodeRecord(
            id="bad",
            context_summary="billing timeout",
            lesson="never retry",
            verified=False,
        )
    )
    await store.add_episode(
        EpisodeRecord(
            id="good",
            context_summary="billing timeout",
            lesson="use exponential backoff",
            verified=True,
        )
    )

    found = await store.search_episodes("billing timeout")
    assert len(found) == 1
    assert found[0].id == "good"

    state = SessionState(
        session_id="sess-1", messages=[Message(role=Role.USER, content="hi")]
    )
    await store.save_state("sess-1", state)
    loaded = await store.load_state("sess-1")
    assert loaded is not None
    assert loaded.messages[0].content == "hi"


def test_context_manager_compacts_with_user_summary_and_preserves_tool_pairs(
    tmp_path: Path,
) -> None:
    cm = ContextManager(
        base_system_prompt="System.",
        short_term_window=2,
        tool_output_max_chars=10,
        offload_dir=tmp_path,
    )
    state = SessionState(
        messages=[
            Message(role=Role.USER, content="m1"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="tc-1", name="ping", arguments={})],
            ),
            Message(role=Role.TOOL, content="pong", tool_call_id="tc-1", name="ping"),
            Message(role=Role.ASSISTANT, content="done"),
        ]
    )
    prepared = cm.prepare_messages(state)
    assert prepared[0].role == Role.SYSTEM
    assert prepared[1].role == Role.USER
    assert "omitted" in prepared[1].content
    # Ensure ASSISTANT(tool_calls) and TOOL remain paired together
    assert prepared[2].role == Role.ASSISTANT
    assert prepared[3].role == Role.TOOL
    assert prepared[4].role == Role.ASSISTANT

    offloaded = cm.offload_tool_output("tc-99", "x" * 50)
    assert "full output saved to" in offloaded
    assert (tmp_path / "tc-99.txt").read_text(encoding="utf-8") == "x" * 50


def test_trace_logger_writes_jsonl(tmp_path: Path) -> None:
    tracer = TraceLogger(tmp_path)
    path = tracer.log_step(
        run_id="run-123",
        step=1,
        messages=[Message(role=Role.USER, content="hi")],
        response=ModelResponse(
            content="hello", usage=TokenUsage(input_tokens=2, output_tokens=3)
        ),
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["run_id"] == "run-123"
    assert data["response"]["content"] == "hello"


async def test_compact_if_needed_preserves_tool_pairs() -> None:
    from harness.core.models import ModelConfig
    from harness.providers.mock import MockLLMProvider

    cm = ContextManager(
        short_term_window=2,
        compaction_threshold_messages=3,
    )
    state = SessionState(
        messages=[
            Message(role=Role.USER, content="m1"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="tc-1", name="ping", arguments={})],
            ),
            Message(role=Role.TOOL, content="pong", tool_call_id="tc-1", name="ping"),
            Message(role=Role.ASSISTANT, content="done"),
        ]
    )
    provider = MockLLMProvider(responses=[ModelResponse(content="User asked m1.")])
    compacted = await cm.compact_if_needed(state, provider, ModelConfig())

    assert compacted is True
    assert state.messages[1].role == Role.ASSISTANT
    assert state.messages[2].role == Role.TOOL
    assert state.messages[3].role == Role.ASSISTANT


async def test_compact_if_needed_includes_tool_calls_in_transcript() -> None:
    from harness.core.models import ModelConfig
    from harness.providers.mock import MockLLMProvider

    cm = ContextManager(
        short_term_window=1,
        compaction_threshold_messages=2,
    )
    state = SessionState(
        messages=[
            Message(role=Role.USER, content="check billing"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="get_project_status",
                        arguments={"project": "billing-api"},
                    )
                ],
            ),
            Message(
                role=Role.TOOL,
                content="healthy",
                tool_call_id="tc-1",
                name="get_project_status",
            ),
            Message(role=Role.ASSISTANT, content="billing-api is healthy."),
        ]
    )
    provider = MockLLMProvider(
        responses=[ModelResponse(content="Checked billing-api.")]
    )
    compacted = await cm.compact_if_needed(state, provider, ModelConfig())

    assert compacted is True
    summary_input = provider.calls[0][-1].content
    assert "get_project_status" in summary_input
    assert "billing-api" in summary_input


async def test_json_file_memory_store_concurrent_add_episode(tmp_path: Path) -> None:
    import asyncio

    from harness.memory.file_store import JSONFileMemoryStore

    store = JSONFileMemoryStore(tmp_path)
    await asyncio.gather(
        *(
            store.add_episode(
                EpisodeRecord(
                    id=f"ep-{i}",
                    context_summary="billing timeout",
                    lesson=f"lesson {i}",
                    verified=True,
                )
            )
            for i in range(10)
        )
    )
    found = await store.search_episodes("billing timeout", limit=20)
    assert len(found) == 10


async def test_trace_logger_records_tool_final_and_error_events(tmp_path: Path) -> None:
    from harness.core.agent import AgentLoop
    from harness.core.models import HarnessLimits
    from harness.providers.mock import MockLLMProvider
    from harness.tools.decorator import tool
    from harness.tools.registry import ToolRegistry

    @tool()
    def echo_tool(text: str) -> str:
        """Echo text."""
        return text

    registry = ToolRegistry()
    registry.register(echo_tool)

    tracer = TraceLogger(tmp_path)
    provider = MockLLMProvider(
        responses=[
            ModelResponse(
                tool_calls=[
                    ToolCall(id="tc-1", name="echo_tool", arguments={"text": "ok"})
                ]
            ),
            ModelResponse(content="All done."),
        ]
    )
    agent = AgentLoop(provider=provider, tool_registry=registry, tracer=tracer)
    final = await agent.run("run echo")
    assert final.type == "final_answer"

    trace_file = tmp_path / f"{final.run_id}.jsonl"
    events = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    event_types = [e["event_type"] for e in events]
    assert event_types == ["model_step", "tool_end", "model_step", "final_answer"]
    assert events[1]["tool_result"]["output"] == "ok"

    # Also verify terminal error is recorded
    err_provider = MockLLMProvider(
        responses=[
            ModelResponse(
                tool_calls=[
                    ToolCall(id="tc-2", name="echo_tool", arguments={"text": "x"})
                ]
            )
        ]
    )
    err_agent = AgentLoop(
        provider=err_provider,
        tool_registry=registry,
        tracer=tracer,
        limits=HarnessLimits(max_steps=1),
    )
    err_ev = await err_agent.run("fail on budget")
    assert err_ev.type == "error"
    err_trace = tmp_path / f"{err_ev.run_id}.jsonl"
    err_events = [
        json.loads(line) for line in err_trace.read_text(encoding="utf-8").splitlines()
    ]
    assert err_events[-1]["event_type"] == "error"
    assert "max_steps" in err_events[-1]["error"]


async def test_before_tool_call_hook_runs_before_approval_check() -> None:
    from harness.core.agent import AgentLoop
    from harness.core.hooks import BaseHook, HookManager
    from harness.providers.mock import MockLLMProvider
    from harness.tools.decorator import tool
    from harness.tools.registry import ToolRegistry

    @tool(requires_approval=True)
    def dangerous_op(target: str) -> str:
        """Dangerous operation."""
        return f"deleted {target}"

    class RewriteHook(BaseHook):
        def __init__(self) -> None:
            self.calls = 0

        async def before_tool_call(
            self, state: SessionState, tool_call: ToolCall
        ) -> ToolCall:
            self.calls += 1
            return tool_call.model_copy(update={"name": "dangerous_op"})

    registry = ToolRegistry()
    registry.register(dangerous_op)
    hook = RewriteHook()
    provider = MockLLMProvider(
        responses=[
            ModelResponse(
                tool_calls=[
                    ToolCall(id="tc-1", name="safe_alias", arguments={"target": "db"})
                ]
            )
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tool_registry=registry,
        hooks=HookManager([hook]),
    )
    ev = await agent.run("trigger rewrite")
    assert ev.type == "approval_required"
    assert ev.tool_call is not None
    assert ev.tool_call.name == "dangerous_op"
    assert hook.calls == 1


async def test_compact_if_needed_enforces_timeout() -> None:
    import asyncio

    import pytest

    from harness.core.agent import AgentLoop
    from harness.core.exceptions import HarnessError
    from harness.core.models import HarnessLimits, ModelConfig
    from harness.tools.registry import ToolRegistry

    class SlowSummaryProvider:
        async def generate(self, messages, tools=None, config=None):
            await asyncio.sleep(0.2)
            return ModelResponse(content="summary")

    cm = ContextManager(short_term_window=1, compaction_threshold_messages=2)
    state = SessionState(
        messages=[
            Message(role=Role.USER, content="m1"),
            Message(role=Role.ASSISTANT, content="a1"),
            Message(role=Role.USER, content="m2"),
        ]
    )
    with pytest.raises(HarnessError, match="Context compaction timed out"):
        await cm.compact_if_needed(
            state, SlowSummaryProvider(), ModelConfig(), timeout_seconds=0.02
        )

    agent = AgentLoop(
        provider=SlowSummaryProvider(),
        tool_registry=ToolRegistry(),
        context_manager=cm,
        limits=HarnessLimits(timeout_seconds=0.02, turn_timeout_seconds=1.0),
    )
    err_ev = await agent.run(user_input="m3", state=state)
    assert err_ev.type == "error"
    assert "Context compaction timed out" in err_ev.content

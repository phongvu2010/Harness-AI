"""Tests for @tool schema generation, ToolRegistry validation, AgentsDirLoader, and MCPBridge."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from harness.core.models import ToolCall
from harness.loaders.agents_dir import AgentsDirLoader
from harness.tools.decorator import tool
from harness.tools.mcp_bridge import MCPBridge
from harness.tools.registry import ToolRegistry


async def test_tool_registry_validates_arguments() -> None:
    @tool(description="Multiply.")
    def multiply(a: int, b: int = 2) -> int:
        return a * b

    registry = ToolRegistry()
    registry.register(multiply)

    ok_res = await registry.execute(
        ToolCall(id="1", name="multiply", arguments={"a": 5})
    )
    assert ok_res.is_error is False
    assert ok_res.output == "10"

    bad_res = await registry.execute(
        ToolCall(id="2", name="multiply", arguments={"a": "not-an-int"})
    )
    assert bad_res.is_error is True
    assert "validation error" in bad_res.output.lower()


async def test_agents_dir_loader_progressive_disclosure(tmp_path: Path) -> None:
    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    (rules_dir / "always.md").write_text(
        "---\ntrigger: always_on\n---\nAlways be concise.", encoding="utf-8"
    )
    (rules_dir / "conditional.md").write_text(
        "---\ntrigger: model_decision\n---\nOnly when asked.", encoding="utf-8"
    )

    skill_dir = tmp_path / "skills" / "deploy-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: deploy-skill\ndescription: Deploy safely.\n---\nStep 1: Run tests.",
        encoding="utf-8",
    )

    loader = AgentsDirLoader(tmp_path)
    bundle = loader.load()

    assert bundle.always_on_rules == ["Always be concise."]
    assert bundle.skill_summaries == [("deploy-skill", "Deploy safely.")]

    read_skill_tool = loader.make_read_skill_tool(bundle.skills)
    registry = ToolRegistry()
    registry.register(read_skill_tool)

    res = await registry.execute(
        ToolCall(id="s1", name="read_skill", arguments={"skill_name": "deploy-skill"})
    )
    assert res.is_error is False
    assert "Step 1: Run tests." in res.output


async def test_mcp_bridge_wrap_session_tool() -> None:
    class FakeSession:
        async def call_tool(self, name: str, arguments: dict) -> SimpleNamespace:
            return SimpleNamespace(
                content=[SimpleNamespace(text=f"called {name} with {arguments}")]
            )

    mcp_tool = SimpleNamespace(
        name="list_tables",
        description="List DB tables",
        inputSchema={"type": "object", "properties": {"schema": {"type": "string"}}},
    )
    wrapped = MCPBridge.wrap_session_tool("postgres", FakeSession(), mcp_tool)
    registry = ToolRegistry()
    registry.register(wrapped)

    res = await registry.execute(
        ToolCall(
            id="m1",
            name="postgres__list_tables",
            arguments={"schema": "public"},
        )
    )
    assert res.is_error is False
    assert "called list_tables" in res.output


async def test_sync_tool_runs_in_worker_thread() -> None:
    import threading

    main_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []

    @tool(description="Check thread.")
    def check_thread() -> str:
        worker_thread_ids.append(threading.get_ident())
        return "ok"

    registry = ToolRegistry()
    registry.register(check_thread)
    res = await registry.execute(ToolCall(id="t1", name="check_thread", arguments={}))

    assert res.is_error is False
    assert len(worker_thread_ids) == 1
    assert worker_thread_ids[0] != main_thread_id


async def test_harness_builder_abuild_wires_mcp_bridge(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    from harness.core.builder import HarnessBuilder
    from harness.tools.mcp_bridge import MCPBridge

    (tmp_path / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"demo": {"command": "echo", "args": []}}}),
        encoding="utf-8",
    )

    called_with: list[dict] = []

    async def fake_register_into(self: MCPBridge, registry: ToolRegistry) -> int:
        called_with.append(self.servers_config)

        @tool(name="demo__hello", description="MCP hello")
        def demo_hello() -> str:
            return "hello from mcp"

        registry.register(demo_hello)
        return 1

    monkeypatch.setattr(MCPBridge, "register_into", fake_register_into)

    builder = HarnessBuilder(
        config={
            "llm": {"provider": "mock"},
            "agents_dir": str(tmp_path),
            "observability": {"enable_tracing": False},
        }
    )
    agent = await builder.abuild()

    assert len(called_with) == 1
    assert "demo" in called_with[0]
    assert agent.mcp_bridge is not None
    assert any(spec.name == "demo__hello" for spec in agent.tool_registry.list_specs())


def test_provider_registry_auto_loads_builtins() -> None:
    from harness.providers.base import ProviderRegistry

    providers = ProviderRegistry.list_providers()
    assert "mock" in providers
    assert "gemini" in providers
    assert "openai" in providers
    assert "litellm" in providers


async def test_openai_compat_helpers_and_stream() -> None:
    from types import SimpleNamespace

    from harness.core.models import Message, ModelConfig, Role, ToolCall, ToolSpec
    from harness.providers.openai import (
        build_openai_kwargs,
        consume_openai_stream,
        to_openai_messages,
    )

    msgs = [
        Message(role=Role.SYSTEM, content="Be concise."),
        Message(role=Role.USER, content="hi"),
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="c1", name="ping", arguments={"x": 1})],
        ),
        Message(role=Role.TOOL, content="pong", tool_call_id="c1", name="ping"),
    ]
    oai_msgs = to_openai_messages(msgs)
    assert oai_msgs[2]["tool_calls"][0]["function"]["name"] == "ping"
    assert oai_msgs[3]["tool_call_id"] == "c1"

    model_name, kwargs = build_openai_kwargs(
        msgs,
        tools=[
            ToolSpec(
                name="ping", description="Ping", parameters_schema={"type": "object"}
            )
        ],
        config=ModelConfig(provider="openai", model="gpt-4o-mini"),
        default_model="gpt-4o-mini",
    )
    assert model_name == "gpt-4o-mini"
    assert kwargs["tools"][0]["function"]["name"] == "ping"

    async def _fake_stream():
        yield SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="Hel",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="tc_1",
                                function=SimpleNamespace(
                                    name="ping", arguments='{"x":'
                                ),
                            )
                        ],
                    )
                )
            ],
        )
        yield SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="lo",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments="1}"),
                            )
                        ],
                    )
                )
            ],
        )

    chunks = [c async for c in consume_openai_stream(_fake_stream(), "gpt-4o-mini")]
    assert [c.delta for c in chunks if c.delta] == ["Hel", "lo"]
    final = chunks[-1].response
    assert final is not None
    assert final.content == "Hello"
    assert final.tool_calls[0].arguments == {"x": 1}
    assert final.usage.total_tokens == 150
    assert final.usage.cost_usd > 0


async def test_harness_builder_build_async_and_compaction_config() -> None:
    from harness.core.builder import HarnessBuilder

    builder = HarnessBuilder(
        config={
            "llm": {"provider": "mock"},
            "memory": {"compaction_threshold_messages": 42},
            "observability": {"enable_tracing": False},
        }
    )
    agent = await builder.build_async()
    assert agent.context_manager.compaction_threshold_messages == 42


def test_tool_decorator_preserves_direct_call() -> None:
    @tool(description="Add two numbers.")
    def add_nums(a: int, b: int = 1) -> int:
        return a + b

    assert add_nums(3, 4) == 7
    assert add_nums(5) == 6


def test_tool_registry_blocks_duplicate_by_default() -> None:
    import pytest

    @tool(name="dup_tool", description="First.")
    def first() -> str:
        return "first"

    @tool(name="dup_tool", description="Second.")
    def second() -> str:
        return "second"

    registry = ToolRegistry()
    registry.register(first)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(second)

    registry.register(second, allow_overwrite=True)
    assert registry._tools["dup_tool"].fn() == "second"


def test_builder_supports_agents_dir_fallback_and_list(
    tmp_path: Path, monkeypatch
) -> None:
    from harness.core.builder import HarnessBuilder

    agents_dir = tmp_path / ".agents"
    (agents_dir / "rules").mkdir(parents=True)
    (agents_dir / "rules" / "core.md").write_text(
        "---\ntrigger: always_on\n---\nUse .agents rule.", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    builder = HarnessBuilder(
        config={
            "llm": {"provider": "mock"},
            "agents_dir": ".agent",
            "observability": {"enable_tracing": False},
        }
    )
    agent = builder.build()
    assert "Use .agents rule." in agent.context_manager.rules

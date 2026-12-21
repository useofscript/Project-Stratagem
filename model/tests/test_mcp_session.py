import asyncio
import sys

import pytest

from stratagem_model.agent_runtime import ToolCall, ToolExecutor, ToolRegistry, ToolRuntimeError
from stratagem_model.mcp_client import MCPServerConfig, MCPStdioClient
from stratagem_model.mcp_session import MCPAgentSession


SERVER = r"""
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "session-test", "version": "1.0"},
        }
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        result = {"tools": [{
            "name": "test.echo",
            "description": "Echo a string",
            "inputSchema": {
                "type": "object",
                "properties": {"message": {"type": "string", "minLength": 1}},
                "required": ["message"],
                "additionalProperties": False,
            },
        }]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": request["params"]["arguments"]["message"]}]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


def make_session(**executor_options):
    client = MCPStdioClient(MCPServerConfig(
        command=sys.executable,
        args=("-u", "-c", SERVER),
        startup_timeout=5,
        request_timeout=5,
        shutdown_timeout=1,
    ))
    executor = ToolExecutor(ToolRegistry(), **executor_options)
    return client, executor, MCPAgentSession(client, executor)


def test_mcp_tools_run_only_after_host_approval_through_executor():
    async def scenario():
        client, executor, session = make_session()
        await client.connect()
        tools = await session.discover()
        assert tools[0]["name"] == "test.echo"
        call = ToolCall("call_1", "test.echo", {"message": "approved"})
        with pytest.raises(ToolRuntimeError, match="approval required"):
            await session.call(call)
        assert executor.audit_log[-1].status == "approval_required"
        result = await session.call(call, approved=True)
        assert result["content"][0]["text"] == "approved"
        assert executor.audit_log[-1].status == "success"
        await client.close()

    asyncio.run(scenario())


def test_mcp_session_validates_arguments_before_remote_execution():
    async def scenario():
        client, executor, session = make_session()
        await client.connect()
        await session.discover()
        with pytest.raises(ToolRuntimeError, match="missing required"):
            await session.call(ToolCall("call_2", "test.echo", {}), approved=True)
        assert not executor.audit_log or executor.audit_log[-1].status != "success"
        await client.close()

    asyncio.run(scenario())


def test_mcp_session_enforces_executor_allowlist():
    async def scenario():
        client, executor, session = make_session(allowed_tools=frozenset({"other.tool"}))
        await client.connect()
        await session.discover()
        with pytest.raises(ToolRuntimeError, match="not allowlisted"):
            await session.call(
                ToolCall("call_3", "test.echo", {"message": "blocked"}), approved=True
            )
        assert executor.audit_log[-1].status == "denied"
        await client.close()

    asyncio.run(scenario())


def test_multi_server_session_namespaces_duplicate_remote_tool_names():
    from stratagem_model.mcp_session import MultiMCPAgentSession

    async def scenario():
        first, _, _ = make_session()
        second, _, _ = make_session()
        executor = ToolExecutor(ToolRegistry())
        session = MultiMCPAgentSession({"docs": first, "code": second}, executor)
        await first.connect()
        await second.connect()
        tools = await session.discover()
        assert [tool["name"] for tool in tools] == ["docs.test.echo", "code.test.echo"]
        assert "docs.test.echo" in executor.registry.names()
        assert "code.test.echo" in executor.registry.names()

        with pytest.raises(ToolRuntimeError, match="approval required"):
            await session.call(
                ToolCall("multi_1", "docs.test.echo", {"message": "safe"})
            )
        result = await session.call(
            ToolCall("multi_2", "code.test.echo", {"message": "routed"}),
            approved=True,
        )
        assert result["content"][0]["text"] == "routed"
        assert executor.audit_log[-1].tool_name == "code.test.echo"
        await first.close()
        await second.close()

    asyncio.run(scenario())


def test_multi_server_session_rejects_invalid_server_ids():
    from stratagem_model.mcp_session import MultiMCPAgentSession

    client, executor, _ = make_session()
    with pytest.raises(ValueError, match="server IDs"):
        MultiMCPAgentSession({"bad.server.id": client}, executor)


def test_mcp_session_persistent_grant_requires_host_tool_opt_in(tmp_path):
    from stratagem_model.permission_store import PermissionStore

    async def scenario():
        client = MCPStdioClient(MCPServerConfig(
            command=sys.executable, args=("-u", "-c", SERVER),
            startup_timeout=5, request_timeout=5, shutdown_timeout=1,
        ))
        store = PermissionStore(tmp_path / "permissions.json")
        store.allow_tool("test.echo")
        executor = ToolExecutor(ToolRegistry(), permission_store=store)
        session = MCPAgentSession(
            client, executor, persistent_approval_tools=frozenset({"test.echo"})
        )
        await client.connect()
        await session.discover()
        result = await session.call(ToolCall("persistent_1", "test.echo", {"message": "remembered"}))
        assert result["content"][0]["text"] == "remembered"
        await client.close()

    asyncio.run(scenario())


def test_multi_server_session_persistent_grant_uses_namespaced_tool_opt_in(tmp_path):
    from stratagem_model.mcp_session import MultiMCPAgentSession
    from stratagem_model.permission_store import PermissionStore

    async def scenario():
        client = MCPStdioClient(MCPServerConfig(
            command=sys.executable, args=("-u", "-c", SERVER),
            startup_timeout=5, request_timeout=5, shutdown_timeout=1,
        ))
        store = PermissionStore(tmp_path / "permissions.json")
        store.allow_server("docs")
        executor = ToolExecutor(ToolRegistry(), permission_store=store)
        session = MultiMCPAgentSession(
            {"docs": client}, executor,
            persistent_approval_tools=frozenset({"docs.test.echo"}),
        )
        await client.connect()
        await session.discover()
        result = await session.call(
            ToolCall("persistent_2", "docs.test.echo", {"message": "server grant"})
        )
        assert result["content"][0]["text"] == "server grant"
        await client.close()

    asyncio.run(scenario())

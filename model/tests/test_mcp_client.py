import asyncio
import sys

import pytest

from stratagem_model.mcp_client import MCPClientError, MCPServerConfig, MCPStdioClient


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
            "serverInfo": {"name": "test-server", "version": "1.0"},
        }
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        result = {"tools": [{
            "name": "test.echo",
            "description": "Echo input",
            "inputSchema": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        }]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": request["params"]["arguments"]["message"]}]}
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "unknown"}}), flush=True)
"""


def config():
    return MCPServerConfig(
        command=sys.executable,
        args=("-u", "-c", SERVER),
        startup_timeout=5,
        request_timeout=5,
        shutdown_timeout=1,
    )


def test_stdio_client_initializes_lists_and_calls_tools():
    async def scenario():
        client = MCPStdioClient(config())
        initialized = await client.connect()
        assert initialized["serverInfo"]["name"] == "test-server"
        tools = await client.list_tools()
        assert tools[0]["name"] == "test.echo"
        result = await client.call_tool("test.echo", {"message": "hello"})
        assert result["content"][0]["text"] == "hello"
        await client.close()
        assert not client.connected

    asyncio.run(scenario())


def test_stdio_client_rejects_calls_before_connecting():
    async def scenario():
        client = MCPStdioClient(config())
        with pytest.raises(MCPClientError, match="not connected"):
            await client.list_tools()

    asyncio.run(scenario())


def test_stdio_client_uses_argument_vector_not_shell_command():
    cfg = config()
    assert isinstance(cfg.args, tuple)
    assert cfg.command == sys.executable


def test_stdio_client_rejects_oversized_server_message():
    oversized_server = (
        "import sys; "
        "request = sys.stdin.readline(); "
        "print('{' + '\\"jsonrpc\\":\\"2.0\\",\\"id\\":1,\\"result\\":{\\"padding\\":\\"' "
        "+ '+ \\"x\\" * 5000 + ' + "\\"}}}', flush=True)"
    )

    async def scenario():
        client = MCPStdioClient(MCPServerConfig(
            command=sys.executable,
            args=("-u", "-c", oversized_server),
            startup_timeout=5,
            request_timeout=5,
            shutdown_timeout=1,
            max_message_bytes=1024,
        ))
        with pytest.raises(MCPClientError, match="message limit"):
            await client.connect()
        assert not client.connected

    asyncio.run(scenario())


def test_stdio_client_rejects_invalid_message_limit():
    with pytest.raises(ValueError, match="max_message_bytes"):
        MCPServerConfig(command=sys.executable, max_message_bytes=100)

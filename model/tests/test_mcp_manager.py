import asyncio
import sys

import pytest

from stratagem_model.mcp_client import MCPClientError, MCPServerConfig
from stratagem_model.mcp_manager import MCPServerManager


SERVER = r"""
import json
import sys
for line in sys.stdin:
    request = json.loads(line)
    if request.get("method") == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0", "id": request["id"],
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "lifecycle-test", "version": "1"}
            }
        }), flush=True)
"""


def good_config():
    return MCPServerConfig(
        command=sys.executable,
        args=("-u", "-c", SERVER),
        startup_timeout=5,
        request_timeout=5,
        shutdown_timeout=1,
    )


def test_manager_starts_stops_and_restarts_server():
    async def scenario():
        manager = MCPServerManager({"docs": good_config()})
        assert manager.status("docs").state == "stopped"
        started = await manager.start("docs")
        assert started.connected and started.state == "running"
        assert started.server_info["name"] == "lifecycle-test"
        restarted = await manager.restart("docs")
        assert restarted.connected and restarted.state == "running"
        stopped = await manager.stop("docs")
        assert not stopped.connected and stopped.state == "stopped"

    asyncio.run(scenario())


def test_failed_server_does_not_prevent_other_server_starting():
    async def scenario():
        manager = MCPServerManager({
            "broken": MCPServerConfig(
                command="stratagem-executable-that-does-not-exist",
                startup_timeout=1,
                request_timeout=1,
                shutdown_timeout=1,
            ),
            "docs": good_config(),
        })
        with pytest.raises(MCPClientError):
            await manager.start("broken")
        assert manager.status("broken").state == "failed"
        assert manager.status("broken").last_error
        healthy = await manager.start("docs")
        assert healthy.connected
        await manager.stop_all()
        assert manager.status("docs").state == "stopped"

    asyncio.run(scenario())


def test_manager_rejects_invalid_server_ids_and_configs():
    with pytest.raises(ValueError, match="server IDs"):
        MCPServerManager({"docs.remote": good_config()})
    with pytest.raises(TypeError, match="MCPServerConfig"):
        MCPServerManager({"docs": object()})


def test_manager_rejects_unknown_server():
    manager = MCPServerManager({"docs": good_config()})
    with pytest.raises(KeyError, match="unknown MCP server"):
        manager.client("missing")

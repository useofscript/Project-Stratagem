"""Permission-gated bridge from discovered MCP tools to ToolExecutor."""
from __future__ import annotations

from typing import Any

from .agent_runtime import ToolCall, ToolDefinition, ToolExecutor, ToolRuntimeError
from .mcp_client import MCPStdioClient


class MCPAgentSession:
    """Register one connected MCP server's tools behind a host approval gate."""

    def __init__(self, client: MCPStdioClient, executor: ToolExecutor):
        self.client = client
        self.executor = executor
        self._discovered: set[str] = set()

    async def discover(self) -> list[dict[str, Any]]:
        """Discover tools and register async handlers without executing any."""
        remote_tools = await self.client.list_tools()
        names: set[str] = set()
        for remote in remote_tools:
            name = remote["name"]
            if name in names or name in self.executor.registry.names():
                raise ToolRuntimeError(f"duplicate registered MCP tool name: {name}")
            names.add(name)

        for remote in remote_tools:
            name = remote["name"]
            schema = remote["inputSchema"]
            description = remote.get("description", "")
            if not isinstance(description, str):
                description = ""

            async def invoke(arguments: dict[str, Any], tool_name: str = name) -> Any:
                return await self.client.call_tool(tool_name, arguments)

            self.executor.registry.register(
                ToolDefinition(
                    name=name,
                    description=description,
                    input_schema=schema,
                    handler=invoke,
                    requires_approval=True,
                )
            )
            self._discovered.add(name)
        return remote_tools

    async def call(self, call: ToolCall, *, approved: bool = False) -> dict[str, Any]:
        """Run a discovered MCP tool only through ToolExecutor policy checks."""
        if not isinstance(call, ToolCall):
            raise ToolRuntimeError("call must be a ToolCall")
        if call.name not in self._discovered:
            raise ToolRuntimeError(f"MCP tool has not been discovered in this session: {call.name}")
        result = await self.executor.execute_async(call, approved=approved)
        if not isinstance(result, dict):
            raise ToolRuntimeError("MCP tool result must be an object")
        return result

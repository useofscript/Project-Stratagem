"""Permission-gated bridge from discovered MCP tools to ToolExecutor."""
from __future__ import annotations

from typing import Any

from .agent_runtime import ToolCall, ToolDefinition, ToolExecutor, ToolRuntimeError
from .mcp_client import MCPStdioClient


class MCPAgentSession:
    """Register one connected MCP server's tools behind a host approval gate."""

    def __init__(
        self,
        client: MCPStdioClient,
        executor: ToolExecutor,
        *,
        persistent_approval_tools: frozenset[str] = frozenset(),
    ):
        if not isinstance(persistent_approval_tools, frozenset) or not all(
            isinstance(name, str) and name for name in persistent_approval_tools
        ):
            raise ValueError("persistent_approval_tools must be a frozenset of non-empty tool names")
        self.client = client
        self.executor = executor
        self.persistent_approval_tools = persistent_approval_tools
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
                    persistent_approval_allowed=name in self.persistent_approval_tools,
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


class MultiMCPAgentSession:
    """Aggregate multiple connected MCP servers with collision-safe tool names.

    A remote tool named 'search' on server 'docs' is exposed as 'docs.search'.
    Every call still passes through the shared executor.
    """

    def __init__(
        self,
        clients: dict[str, MCPStdioClient],
        executor: ToolExecutor,
        *,
        persistent_approval_tools: frozenset[str] = frozenset(),
    ):
        import re

        if not isinstance(persistent_approval_tools, frozenset) or not all(
            isinstance(name, str) and name for name in persistent_approval_tools
        ):
            raise ValueError("persistent_approval_tools must be a frozenset of namespaced tool names")
        if not isinstance(clients, dict) or not clients:
            raise ValueError("clients must be a non-empty server-id mapping")
        for server_id, client in clients.items():
            if not isinstance(server_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", server_id):
                raise ValueError("server IDs must contain 1-64 letters, digits, underscores, or hyphens")
            if not isinstance(client, MCPStdioClient):
                raise TypeError(f"client for server {server_id!r} must be MCPStdioClient")
        self.clients = dict(clients)
        self.executor = executor
        self.persistent_approval_tools = persistent_approval_tools
        self._routes: dict[str, tuple[MCPStdioClient, str]] = {}

    async def discover(self) -> list[dict[str, Any]]:
        """Discover all configured servers and register namespaced tools."""
        pending: list[tuple[str, str, MCPStdioClient, dict[str, Any]]] = []
        qualified_names: set[str] = set()
        existing = set(self.executor.registry.names())

        for server_id, client in self.clients.items():
            remote_tools = await client.list_tools()
            remote_names: set[str] = set()
            for remote in remote_tools:
                name = remote["name"]
                if name in remote_names:
                    raise ToolRuntimeError(f"server {server_id} returned duplicate tool name: {name}")
                remote_names.add(name)
                qualified = f"{server_id}.{name}"
                if qualified in existing or qualified in qualified_names:
                    raise ToolRuntimeError(f"duplicate registered MCP tool name: {qualified}")
                qualified_names.add(qualified)
                pending.append((server_id, qualified, client, remote))

        discovered: list[dict[str, Any]] = []
        for server_id, qualified, client, remote in pending:
            remote_name = remote["name"]
            description = remote.get("description", "")
            if not isinstance(description, str):
                description = ""

            async def invoke(arguments: dict[str, Any], target: MCPStdioClient = client,
                             tool_name: str = remote_name) -> Any:
                return await target.call_tool(tool_name, arguments)

            self.executor.registry.register(
                ToolDefinition(
                    name=qualified,
                    description=f"[{server_id}] {description}".strip(),
                    input_schema=remote["inputSchema"],
                    handler=invoke,
                    requires_approval=True,
                    persistent_approval_allowed=qualified in self.persistent_approval_tools,
                )
            )
            self._routes[qualified] = (client, remote_name)
            discovered.append({
                "name": qualified,
                "server": server_id,
                "remote_name": remote_name,
                "description": description,
                "inputSchema": remote["inputSchema"],
            })
        return discovered

    async def call(self, call: ToolCall, *, approved: bool = False) -> dict[str, Any]:
        """Execute a namespaced remote call under shared host policy."""
        if not isinstance(call, ToolCall):
            raise ToolRuntimeError("call must be a ToolCall")
        if call.name not in self._routes:
            raise ToolRuntimeError(f"MCP tool has not been discovered in this session: {call.name}")
        result = await self.executor.execute_async(call, approved=approved)
        if not isinstance(result, dict):
            raise ToolRuntimeError("MCP tool result must be an object")
        return result

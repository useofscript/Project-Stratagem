"""Lifecycle management for explicitly configured local MCP stdio servers.

This layer owns process startup/shutdown only. Tool discovery and execution
remain in MCPAgentSession/MultiMCPAgentSession and ToolExecutor.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Mapping

from .mcp_client import MCPClientError, MCPServerConfig, MCPStdioClient


_SERVER_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True)
class MCPServerStatus:
    server_id: str
    state: str
    connected: bool
    server_info: dict | None
    last_error: str | None


class MCPServerManager:
    """Own a set of configured MCP clients and isolate server lifecycle failures.

    Server IDs are host-defined aliases, never model-provided values. Calls are
    serialized so start/stop/restart cannot race on the same client or manager.
    """

    def __init__(self, configs: Mapping[str, MCPServerConfig]):
        if not isinstance(configs, Mapping):
            raise TypeError("configs must be a server-id mapping")
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPStdioClient] = {}
        self._states: dict[str, str] = {}
        self._errors: dict[str, str | None] = {}
        for server_id, config in configs.items():
            if not isinstance(server_id, str) or not _SERVER_ID.fullmatch(server_id):
                raise ValueError("server IDs must contain 1-64 letters, digits, underscores, or hyphens")
            if not isinstance(config, MCPServerConfig):
                raise TypeError(f"config for server {server_id!r} must be MCPServerConfig")
            self._configs[server_id] = config
            self._clients[server_id] = MCPStdioClient(config)
            self._states[server_id] = "stopped"
            self._errors[server_id] = None
        self._lock = asyncio.Lock()

    @property
    def server_ids(self) -> tuple[str, ...]:
        return tuple(self._configs)

    def client(self, server_id: str) -> MCPStdioClient:
        """Return the owned client for session construction; does not connect it."""
        self._require_server(server_id)
        return self._clients[server_id]

    def _require_server(self, server_id: str) -> None:
        if not isinstance(server_id, str) or server_id not in self._clients:
            raise KeyError(f"unknown MCP server: {server_id}")

    async def start(self, server_id: str) -> MCPServerStatus:
        self._require_server(server_id)
        async with self._lock:
            client = self._clients[server_id]
            if client.connected:
                self._states[server_id] = "running"
                return self.status(server_id)
            self._states[server_id] = "starting"
            self._errors[server_id] = None
            try:
                await client.connect()
            except Exception as exc:
                await client.close()
                self._states[server_id] = "failed"
                self._errors[server_id] = type(exc).__name__
                raise
            self._states[server_id] = "running"
            return self.status(server_id)

    async def stop(self, server_id: str) -> MCPServerStatus:
        self._require_server(server_id)
        async with self._lock:
            await self._clients[server_id].close()
            self._states[server_id] = "stopped"
            self._errors[server_id] = None
            return self.status(server_id)

    async def restart(self, server_id: str) -> MCPServerStatus:
        self._require_server(server_id)
        async with self._lock:
            client = self._clients[server_id]
            await client.close()
            self._states[server_id] = "starting"
            self._errors[server_id] = None
            try:
                await client.connect()
            except Exception as exc:
                await client.close()
                self._states[server_id] = "failed"
                self._errors[server_id] = type(exc).__name__
                raise
            self._states[server_id] = "running"
            return self.status(server_id)

    async def stop_all(self) -> dict[str, MCPServerStatus]:
        async with self._lock:
            for server_id, client in self._clients.items():
                try:
                    await client.close()
                    self._states[server_id] = "stopped"
                    self._errors[server_id] = None
                except Exception as exc:
                    self._states[server_id] = "failed"
                    self._errors[server_id] = type(exc).__name__
            return self.status_all()

    def status(self, server_id: str) -> MCPServerStatus:
        self._require_server(server_id)
        client = self._clients[server_id]
        connected = client.connected
        state = "running" if connected else self._states[server_id]
        if self._states[server_id] == "running" and not connected:
            state = "failed"
        return MCPServerStatus(
            server_id=server_id,
            state=state,
            connected=connected,
            server_info=client.server_info,
            last_error=self._errors[server_id],
        )

    def status_all(self) -> dict[str, MCPServerStatus]:
        return {server_id: self.status(server_id) for server_id in self._configs}

    async def __aenter__(self) -> "MCPServerManager":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.stop_all()

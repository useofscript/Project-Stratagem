"""Async MCP client for trusted local servers using the stdio transport.

The client launches an explicitly configured executable without a shell. It
implements the MCP JSON-RPC initialize, tools/list, and tools/call flow.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class MCPClientError(RuntimeError):
    """MCP server, transport, or protocol failure."""


@dataclass(frozen=True)
class MCPServerConfig:
    command: str
    args: tuple[str, ...] = ()
    cwd: str | None = None
    env: Mapping[str, str] | None = None
    startup_timeout: float = 10.0
    request_timeout: float = 30.0
    shutdown_timeout: float = 2.0
    max_message_bytes: int = 2_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command.strip():
            raise ValueError("MCP server command must be a non-empty executable path")
        if not all(isinstance(arg, str) for arg in self.args):
            raise ValueError("MCP server args must contain only strings")
        if min(self.startup_timeout, self.request_timeout, self.shutdown_timeout) <= 0:
            raise ValueError("MCP timeouts must be positive")
        if not isinstance(self.max_message_bytes, int) or isinstance(self.max_message_bytes, bool) or self.max_message_bytes < 1024:
            raise ValueError("max_message_bytes must be an integer of at least 1024")
        if self.env is not None and not all(
            isinstance(key, str) and isinstance(value, str) for key, value in self.env.items()
        ):
            raise ValueError("MCP environment keys and values must be strings")


class MCPStdioClient:
    """Single-session MCP stdio client. Not thread-safe; use one instance per server."""

    def __init__(self, config: MCPServerConfig, *, client_name: str = "Stratagem", client_version: str = "0.1.0"):
        self.config = config
        self.client_name = client_name
        self.client_version = client_version
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._request_lock = asyncio.Lock()
        self.server_info: dict[str, Any] | None = None
        self.server_capabilities: dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def connect(self) -> dict[str, Any]:
        if self.connected:
            raise MCPClientError("MCP client is already connected")
        env = dict(os.environ) if self.config.env is None else dict(self.config.env)
        try:
            self._process = await asyncio.wait_for(
                asyncio.create_subprocess_exec(
                    self.config.command,
                    *self.config.args,
                    cwd=self.config.cwd,
                    env=env,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    limit=self.config.max_message_bytes,
                ),
                timeout=self.config.startup_timeout,
            )
            result = await asyncio.wait_for(
                self._request(
                    "initialize",
                    {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": self.client_name, "version": self.client_version},
                    },
                ),
                timeout=self.config.startup_timeout,
            )
            if not isinstance(result, dict):
                raise MCPClientError("MCP initialize response must be an object")
            protocol = result.get("protocolVersion")
            if not isinstance(protocol, str) or not protocol:
                raise MCPClientError("MCP initialize response omitted protocolVersion")
            self.server_capabilities = result.get("capabilities", {})
            self.server_info = result.get("serverInfo", {})
            await self._notify("notifications/initialized")
            return result
        except (OSError, asyncio.TimeoutError, MCPClientError) as exc:
            await self.close()
            if isinstance(exc, MCPClientError):
                raise
            raise MCPClientError(f"MCP server failed to initialize: {type(exc).__name__}") from exc

    async def list_tools(self) -> list[dict[str, Any]]:
        self._require_connected()
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor is not None else {}
            result = await self._request("tools/list", params)
            if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
                raise MCPClientError("MCP tools/list response must contain a tools array")
            for tool in result["tools"]:
                if not isinstance(tool, dict):
                    raise MCPClientError("MCP tools/list returned a malformed tool")
                name = tool.get("name")
                schema = tool.get("inputSchema")
                if not isinstance(name, str) or not name.strip() or not isinstance(schema, dict):
                    raise MCPClientError("MCP tool must contain a name and inputSchema object")
                tools.append(tool)
            next_cursor = result.get("nextCursor")
            if next_cursor is None:
                return tools
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                raise MCPClientError("MCP tools/list returned an invalid or repeated cursor")
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        self._require_connected()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not isinstance(arguments, Mapping):
            raise ValueError("tool arguments must be an object")
        result = await self._request("tools/call", {"name": name, "arguments": dict(arguments)})
        if not isinstance(result, dict):
            raise MCPClientError("MCP tools/call response must be an object")
        return result

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        async with self._request_lock:
            process = self._require_connected()
            if process.stdin is None or process.stdout is None:
                raise MCPClientError("MCP stdio pipes are unavailable")
            request_id = self._next_id
            self._next_id += 1
            payload = json.dumps(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8") + b"\n"
            try:
                process.stdin.write(payload)
                await asyncio.wait_for(process.stdin.drain(), timeout=self.config.request_timeout)
                while True:
                    try:
                        line = await asyncio.wait_for(
                            process.stdout.readline(), timeout=self.config.request_timeout
                        )
                    except ValueError as exc:
                        raise MCPClientError(
                            f"MCP {method} response exceeded the configured message limit"
                        ) from exc
                    if not line:
                        raise MCPClientError("MCP server closed stdout before replying")
                    try:
                        message = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise MCPClientError("MCP server emitted invalid JSON-RPC data on stdout") from exc
                    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                        raise MCPClientError("MCP server emitted an invalid JSON-RPC message")
                    # Servers may send notifications while a request is pending.
                    if "id" not in message:
                        continue
                    if message["id"] != request_id:
                        raise MCPClientError("MCP server response ID did not match the request")
                    if "error" in message:
                        error = message["error"]
                        if not isinstance(error, dict):
                            raise MCPClientError("MCP server returned a malformed JSON-RPC error")
                        raise MCPClientError(
                            f"MCP {method} failed ({error.get('code', 'unknown')}): "
                            f"{str(error.get('message', 'server error'))[:500]}"
                        )
                    result = message.get("result")
                    if not isinstance(result, dict):
                        raise MCPClientError(f"MCP {method} returned no result object")
                    return result
            except asyncio.TimeoutError as exc:
                raise MCPClientError(f"MCP {method} timed out") from exc
            except (BrokenPipeError, ConnectionError) as exc:
                raise MCPClientError(f"MCP {method} transport failed") from exc

    async def _notify(self, method: str) -> None:
        process = self._require_connected()
        if process.stdin is None:
            raise MCPClientError("MCP stdin is unavailable")
        payload = json.dumps({"jsonrpc": "2.0", "method": method}, separators=(",", ":")).encode() + b"\n"
        try:
            process.stdin.write(payload)
            await asyncio.wait_for(process.stdin.drain(), timeout=self.config.request_timeout)
        except (BrokenPipeError, ConnectionError, asyncio.TimeoutError) as exc:
            raise MCPClientError(f"MCP notification {method} failed") from exc

    def _require_connected(self) -> asyncio.subprocess.Process:
        if not self.connected or self._process is None:
            raise MCPClientError("MCP client is not connected")
        return self._process

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.returncode is None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=self.config.shutdown_timeout)
            except asyncio.TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=self.config.shutdown_timeout)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()

    async def __aenter__(self) -> "MCPStdioClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

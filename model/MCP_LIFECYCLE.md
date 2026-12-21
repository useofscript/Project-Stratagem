# MCP server lifecycle

`MCPServerManager` owns configured local stdio server processes. Server IDs
are host-defined aliases and are validated before any process is launched.

```python
from stratagem_model import (
    MCPServerConfig, MCPServerManager, MultiMCPAgentSession,
    ToolExecutor, ToolRegistry,
)

executor = ToolExecutor(ToolRegistry())
manager = MCPServerManager({
    "docs": MCPServerConfig(command="npx", args=("-y", "trusted-docs-server")),
    "code": MCPServerConfig(command="python", args=("-m", "trusted_code_server")),
})

await manager.start("docs")
await manager.start("code")
print(manager.status_all())

# Build the existing permission-gated session over manager-owned clients.
session = MultiMCPAgentSession(
    {"docs": manager.client("docs"), "code": manager.client("code")},
    executor,
)
await session.discover()

await manager.stop("docs")
await manager.stop_all()
```

The manager provides `start`, `stop`, `restart`, `status`, `status_all`,
and `stop_all`. A failure starting one server is recorded against that server
and does not prevent another server from starting. The manager does not
discover tools, grant permissions, or execute calls; those remain the
responsibility of `MultiMCPAgentSession` and `ToolExecutor`.

Only configure executables and packages the host explicitly trusts. The
manager does not provide remote HTTP/OAuth transports, automatic package
installation, or a desktop consent UI. Hosts should surface each server's
state and last error and should call `stop_all` during orderly shutdown.

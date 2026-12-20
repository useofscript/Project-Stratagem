## MCP stdio client

The optional Python agent package includes an asynchronous MCP stdio client
for explicitly configured local server processes. It starts the configured
executable with an argument vector (never through a shell), negotiates the
MCP initialize handshake, lists tools including paginated results, and sends
tools/call requests. The client does not automatically execute model requests:
discovered schemas must be validated and calls must pass through the
permission-gated executor and a host-controlled approval flow.

Example:

```python
import asyncio
from stratagem_model.mcp_client import MCPServerConfig, MCPStdioClient

async def main():
    config = MCPServerConfig(
        command="npx",
        args=("-y", "@example/trusted-mcp-server"),
        request_timeout=30,
    )
    async with MCPStdioClient(config) as client:
        for tool in await client.list_tools():
            print(tool["name"], tool["inputSchema"])

asyncio.run(main())
```

Only launch MCP servers whose executable, package source, and dependencies
you trust. The default environment is inherited from the parent process;
supply an explicit `env` mapping to constrain it. Server stderr is discarded
to avoid pipe deadlocks. The current client supports stdio only; remote HTTP
transports, OAuth, server trust UI, and persistent approvals are not included.

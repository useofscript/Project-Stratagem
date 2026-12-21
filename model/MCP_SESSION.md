## MCP permission gateway

The MCP session adapter connects tool discovery to the shared permission-gated
executor. After an explicitly configured MCP server is connected, the host can
call `MCPAgentSession.discover()` to register its tools and input schemas.
Discovery does not invoke any remote tool.

Model-generated calls must be converted to `ToolCall` values and submitted
through `MCPAgentSession.call()`. The adapter routes them through the same
executor policy as local handlers: registered tool check, denylist, optional
allowlist, JSON argument validation, per-turn limit, explicit host approval,
result-size validation, and content-free audit event. Async MCP handlers are
awaited inside the executor rather than bypassing it.

The `approved` argument is a host decision, not a model field. Production
integrations must derive it from a real user-consent interaction and must not
pass model-generated approval values through. The adapter supports one
connected stdio server per session; multi-server name isolation, persistent
approval policies, and desktop consent UI remain future work.


## Multiple MCP servers

Use `MultiMCPAgentSession` when the host has several independently
configured and connected stdio clients. Each server receives a stable host
alias, and remote tool names are exposed with that alias as a namespace.
For example, a remote `search` tool on the `docs` server becomes
`docs.search`, while the same remote name on `code` becomes
`code.search`. This prevents name collisions without changing the server's
own tool name or request payload.

All namespaced calls share one `ToolExecutor`, so allowlists, denylists,
per-turn call limits, argument validation, result-size limits, and approval
remain centralized. Server aliases are host configuration, not model input.
The host must connect and trust each process before constructing the session.


## Persistent permission decisions

`PermissionStore` provides a local, versioned JSON store for explicit
allow/deny decisions at either tool or server scope. Tool-level decisions take
precedence over server-level decisions. Decisions can be permanent or assigned
a positive TTL, and can be revoked or cleared. Writes use a temporary file and
atomic replacement; on POSIX systems the file is restricted to owner access
where supported. Corrupt or unreadable policy data fails closed.

The executor accepts an optional permission store. A stored deny always
blocks execution, including when a caller passes `approved=True`. A stored
allow does **not** automatically authorize every tool: the registered
`ToolDefinition` must explicitly set `persistent_approval_allowed=True`.
For MCP sessions, the host opts in by passing an exact set of tool names to
`persistent_approval_tools`. For a multi-server session, use namespaced names
such as `docs.search`. This prevents a broad server grant from silently
making destructive tools persistent.

Example:

```python
from stratagem_model import PermissionStore, ToolExecutor, ToolRegistry

permissions = PermissionStore(r"C:\\Users\\YOU\\AppData\\Local\\Stratagem\\permissions.json")
permissions.allow_server("docs", ttl_seconds=7 * 24 * 60 * 60)
permissions.deny_tool("docs.delete")
executor = ToolExecutor(ToolRegistry(), permission_store=permissions)

# Remove an individual decision when access should be revoked.
permissions.revoke("tool", "docs.delete")
```

The store records permission metadata only. It does not record tool arguments,
tool outputs, credentials, or approval-dialog history. The desktop host must
keep the permission file in a user-private application-data directory and
present controls to inspect, expire, and revoke decisions. Persistent grants
are only a convenience for host-designated low-risk tools; destructive or
sensitive tools should remain confirmation-gated on every call.

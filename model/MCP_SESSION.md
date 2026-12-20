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

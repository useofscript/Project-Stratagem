## Tool execution runtime boundary

The experimental Python agent runtime provides permission-gated primitives for
trusted host integrations. A host must explicitly register a tool handler and
its JSON input schema. Model-generated tool names never cause discovery or
execution by themselves.

Every tool is denied unless it is registered and permitted by the executor's
allowlist/denylist. Tool definitions require explicit approval by default;
callers must pass an approval decision obtained from a user-facing consent
flow. The runtime validates arguments before invoking a handler, limits calls
per turn and result size, and records an audit event without storing argument
or result contents.

This is not yet an MCP transport/client. It does not connect to remote servers,
discover tools, persist approvals, or provide a user interface for consent.
Those capabilities must be layered on top of these primitives without
weakening the permission boundary.

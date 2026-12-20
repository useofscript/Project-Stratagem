"""Permission-gated execution primitives for Stratagem tool calls.

This module deliberately does not discover or connect to MCP servers. A host
must explicitly register trusted handlers and obtain approval before execution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Mapping


class ToolRuntimeError(ValueError):
    """A tool call is invalid, unavailable, or not authorized."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    input_schema: Mapping[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    description: str = ""
    requires_approval: bool = True
    persistent_approval_allowed: bool = False


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AuditEvent:
    call_id: str
    tool_name: str
    status: str
    timestamp: float
    detail: str = ""


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolDefinition] = field(default_factory=dict)

    def register(self, definition: ToolDefinition) -> None:
        if not definition.name or not isinstance(definition.name, str):
            raise ToolRuntimeError("tool name must be a non-empty string")
        if definition.name in self._tools:
            raise ToolRuntimeError(f"tool already registered: {definition.name}")
        if not callable(definition.handler):
            raise ToolRuntimeError("tool handler must be callable")
        if not isinstance(definition.input_schema, Mapping):
            raise ToolRuntimeError("tool input_schema must be an object")
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolRuntimeError(f"unknown tool: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))


def _matches_type(value: Any, expected: str) -> bool:
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if expected not in checks:
        raise ToolRuntimeError(f"unsupported schema type: {expected}")
    return checks[expected](value)


def validate_json_schema(value: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    """Validate the practical JSON Schema subset used by MCP input schemas."""
    if not isinstance(schema, Mapping):
        raise ToolRuntimeError(f"{path}: schema must be an object")
    supported_keywords = {
        "$schema", "title", "description", "default", "examples",
        "type", "properties", "required", "additionalProperties", "items",
        "enum", "minLength", "maxLength", "minimum", "maximum",
        "minItems", "maxItems", "minProperties", "maxProperties",
    }
    unsupported = set(schema) - supported_keywords
    if unsupported:
        names = ", ".join(sorted(str(key) for key in unsupported))
        raise ToolRuntimeError(f"{path}: unsupported schema keywords: {names}")
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, item) for item in types):
            raise ToolRuntimeError(f"{path}: expected type {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolRuntimeError(f"{path}: value is not an allowed enum member")

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, Mapping) or not isinstance(required, list):
            raise ToolRuntimeError(f"{path}: invalid object schema")
        missing = [key for key in required if key not in value]
        if missing:
            raise ToolRuntimeError(f"{path}: missing required properties: {', '.join(missing)}")
        additional = schema.get("additionalProperties", True)
        if not isinstance(additional, (bool, Mapping)):
            raise ToolRuntimeError(f"{path}: additionalProperties must be a boolean or schema")
        extras = set(value) - set(properties)
        if additional is False and extras:
            raise ToolRuntimeError(f"{path}: unexpected properties: {', '.join(sorted(extras))}")
        for key, item in value.items():
            if key in properties:
                validate_json_schema(item, properties[key], f"{path}.{key}")
            elif isinstance(additional, Mapping):
                validate_json_schema(item, additional, f"{path}.{key}")
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            raise ToolRuntimeError(f"{path}: too few properties")
        if "maxProperties" in schema and len(value) > schema["maxProperties"]:
            raise ToolRuntimeError(f"{path}: too many properties")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ToolRuntimeError(f"{path}: too few items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolRuntimeError(f"{path}: too many items")
        if "items" in schema:
            for index, item in enumerate(value):
                validate_json_schema(item, schema["items"], f"{path}[{index}]")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ToolRuntimeError(f"{path}: string is too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ToolRuntimeError(f"{path}: string is too long")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolRuntimeError(f"{path}: number is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolRuntimeError(f"{path}: number is above maximum")


@dataclass
class ToolExecutor:
    registry: ToolRegistry
    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = frozenset()
    max_calls_per_turn: int = 4
    max_result_bytes: int = 1_000_000
    permission_store: Any | None = None
    audit_log: list[AuditEvent] = field(default_factory=list)
    _executed_this_turn: int = 0

    def begin_turn(self) -> None:
        self._executed_this_turn = 0

    def _authorize(self, call: ToolCall, *, approved: bool) -> ToolDefinition:
        if not isinstance(call, ToolCall):
            raise ToolRuntimeError("call must be a ToolCall")
        if not call.id or not isinstance(call.id, str):
            raise ToolRuntimeError("tool call id must be a non-empty string")
        if not isinstance(call.name, str) or not call.name.strip():
            raise ToolRuntimeError("tool call name must be a non-empty string")
        if not isinstance(call.arguments, dict):
            raise ToolRuntimeError("tool arguments must be an object")
        if not isinstance(approved, bool):
            raise ToolRuntimeError("approval must be a host-supplied boolean")
        tool = self.registry.get(call.name)
        if call.name in self.denied_tools:
            self._audit(call, "denied", "tool is denied by policy")
            raise ToolRuntimeError(f"tool denied by policy: {call.name}")
        if self.allowed_tools is not None and call.name not in self.allowed_tools:
            self._audit(call, "denied", "tool is not allowlisted")
            raise ToolRuntimeError(f"tool is not allowlisted: {call.name}")
        stored_decision = None
        if self.permission_store is not None:
            try:
                stored_decision = self.permission_store.decision_for(call.name)
            except Exception as exc:
                self._audit(call, "denied", "persistent permission lookup failed")
                raise ToolRuntimeError("persistent permission lookup failed closed") from exc
        if stored_decision == "deny":
            self._audit(call, "denied", "persistent permission denied this tool")
            raise ToolRuntimeError(f"tool denied by persistent permission: {call.name}")
        persistent_approval = (
            stored_decision == "allow" and tool.persistent_approval_allowed
        )
        if tool.requires_approval and not approved and not persistent_approval:
            self._audit(call, "approval_required", "handler was not invoked")
            raise ToolRuntimeError(f"approval required for tool: {call.name}")
        if self._executed_this_turn >= self.max_calls_per_turn:
            self._audit(call, "denied", "per-turn execution limit reached")
            raise ToolRuntimeError("per-turn tool execution limit reached")
        validate_json_schema(call.arguments, tool.input_schema)
        self._executed_this_turn += 1
        return tool

    def _validate_result(self, result: Any) -> None:
        try:
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ToolRuntimeError("tool result must be finite JSON data") from exc
        if len(encoded) > self.max_result_bytes:
            raise ToolRuntimeError("tool result exceeds configured size limit")

    def execute(self, call: ToolCall, *, approved: bool = False) -> Any:
        """Execute a synchronous handler after validation and explicit approval."""
        tool = self._authorize(call, approved=approved)
        try:
            result = tool.handler(call.arguments)
            if hasattr(result, "__await__"):
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                raise ToolRuntimeError("async tool handler requires execute_async")
            self._validate_result(result)
        except Exception as exc:
            self._audit(call, "error", type(exc).__name__)
            if isinstance(exc, ToolRuntimeError):
                raise
            raise ToolRuntimeError(f"tool execution failed: {type(exc).__name__}") from exc
        self._audit(call, "success")
        return result

    async def execute_async(self, call: ToolCall, *, approved: bool = False) -> Any:
        """Execute a synchronous or asynchronous handler under the same policy."""
        tool = self._authorize(call, approved=approved)
        try:
            result = tool.handler(call.arguments)
            if hasattr(result, "__await__"):
                result = await result
            self._validate_result(result)
        except Exception as exc:
            self._audit(call, "error", type(exc).__name__)
            if isinstance(exc, ToolRuntimeError):
                raise
            raise ToolRuntimeError(f"tool execution failed: {type(exc).__name__}") from exc
        self._audit(call, "success")
        return result

    def _audit(self, call: ToolCall, status: str, detail: str = "") -> None:
        # Arguments and result content are intentionally excluded from the audit log.
        self.audit_log.append(AuditEvent(call.id, call.name, status, time.time(), detail))

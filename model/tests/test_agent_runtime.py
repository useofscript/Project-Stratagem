import pytest

from stratagem_model.agent_runtime import (
    ToolCall,
    ToolDefinition,
    ToolExecutor,
    ToolRegistry,
    ToolRuntimeError,
    validate_json_schema,
)


def weather_handler(arguments):
    return {"location": arguments["location"], "temperature_c": 12}


def make_executor(**kwargs):
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="weather.forecast",
        description="Return a forecast",
        input_schema={
            "type": "object",
            "properties": {"location": {"type": "string", "minLength": 2}},
            "required": ["location"],
            "additionalProperties": False,
        },
        handler=weather_handler,
    ))
    return ToolExecutor(registry, **kwargs)


def test_tool_execution_requires_explicit_approval_and_does_not_call_handler():
    calls = []
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        "test.echo", {"type": "object"}, lambda args: calls.append(args)
    ))
    executor = ToolExecutor(registry)
    with pytest.raises(ToolRuntimeError, match="approval required"):
        executor.execute(ToolCall("c1", "test.echo", {"x": 1}))
    assert calls == []
    assert executor.audit_log[-1].status == "approval_required"


def test_validated_approved_tool_call_executes_and_is_audited():
    executor = make_executor()
    result = executor.execute(
        ToolCall("c1", "weather.forecast", {"location": "Tokyo"}), approved=True
    )
    assert result == {"location": "Tokyo", "temperature_c": 12}
    assert executor.audit_log[-1].status == "success"


def test_unknown_or_non_allowlisted_tools_are_rejected():
    executor = make_executor(allowed_tools=frozenset({"other.tool"}))
    with pytest.raises(ToolRuntimeError, match="not allowlisted"):
        executor.execute(ToolCall("c1", "weather.forecast", {"location": "Tokyo"}), approved=True)
    with pytest.raises(ToolRuntimeError, match="unknown tool"):
        executor.execute(ToolCall("c2", "missing.tool", {}), approved=True)


def test_denied_tool_overrides_allowlist_and_approval():
    executor = make_executor(
        allowed_tools=frozenset({"weather.forecast"}),
        denied_tools=frozenset({"weather.forecast"}),
    )
    with pytest.raises(ToolRuntimeError, match="denied by policy"):
        executor.execute(ToolCall("c1", "weather.forecast", {"location": "Tokyo"}), approved=True)


def test_schema_validation_rejects_missing_extra_and_wrong_types():
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer", "minimum": 1}},
        "required": ["count"],
        "additionalProperties": False,
    }
    with pytest.raises(ToolRuntimeError, match="missing required"):
        validate_json_schema({}, schema)
    with pytest.raises(ToolRuntimeError, match="unexpected properties"):
        validate_json_schema({"count": 2, "extra": True}, schema)
    with pytest.raises(ToolRuntimeError, match="expected type"):
        validate_json_schema({"count": True}, schema)


def test_per_turn_limit_and_reset():
    executor = make_executor(max_calls_per_turn=1)
    call = ToolCall("c1", "weather.forecast", {"location": "Tokyo"})
    executor.execute(call, approved=True)
    with pytest.raises(ToolRuntimeError, match="per-turn"):
        executor.execute(ToolCall("c2", "weather.forecast", {"location": "Oslo"}), approved=True)
    executor.begin_turn()
    assert executor.execute(ToolCall("c3", "weather.forecast", {"location": "Oslo"}), approved=True)


def test_audit_log_does_not_store_arguments():
    executor = make_executor()
    executor.execute(ToolCall("c1", "weather.forecast", {"location": "Private Place"}), approved=True)
    assert "Private Place" not in repr(executor.audit_log)


def test_schema_validation_fails_closed_on_unsupported_constraints():
    with pytest.raises(ToolRuntimeError, match="unsupported schema keywords: pattern"):
        validate_json_schema("abc", {"type": "string", "pattern": "^[a-z]+$"})


def test_async_tool_handler_uses_same_approval_and_audit_policy():
    import asyncio

    async def scenario():
        calls = []
        async def handler(arguments):
            calls.append(arguments["value"])
            return {"value": arguments["value"]}

        registry = ToolRegistry()
        registry.register(ToolDefinition(
            "async.echo",
            {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]},
            handler,
        ))
        executor = ToolExecutor(registry)
        call = ToolCall("async_1", "async.echo", {"value": "hello"})
        with pytest.raises(ToolRuntimeError, match="approval required"):
            await executor.execute_async(call)
        assert calls == []
        result = await executor.execute_async(call, approved=True)
        assert result == {"value": "hello"}
        assert executor.audit_log[-1].status == "success"

    asyncio.run(scenario())


def test_persistent_allow_only_bypasses_approval_for_explicitly_opted_in_tool(tmp_path):
    from stratagem_model.permission_store import PermissionStore

    calls = []
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        "docs.search",
        {"type": "object"},
        lambda args: calls.append(args) or {"ok": True},
        persistent_approval_allowed=True,
    ))
    store = PermissionStore(tmp_path / "permissions.json")
    store.allow_tool("docs.search")
    executor = ToolExecutor(registry, permission_store=store)

    assert executor.execute(ToolCall("p1", "docs.search", {})) == {"ok": True}
    assert calls == [{}]


def test_persistent_allow_does_not_bypass_approval_for_default_tool(tmp_path):
    from stratagem_model.permission_store import PermissionStore

    registry = ToolRegistry()
    registry.register(ToolDefinition("docs.delete", {"type": "object"}, lambda args: {"ok": True}))
    store = PermissionStore(tmp_path / "permissions.json")
    store.allow_tool("docs.delete")
    executor = ToolExecutor(registry, permission_store=store)

    with pytest.raises(ToolRuntimeError, match="approval required"):
        executor.execute(ToolCall("p2", "docs.delete", {}))
    assert executor.audit_log[-1].status == "approval_required"


def test_persistent_deny_overrides_per_call_approval(tmp_path):
    from stratagem_model.permission_store import PermissionStore

    registry = ToolRegistry()
    registry.register(ToolDefinition(
        "docs.search", {"type": "object"}, lambda args: {"ok": True},
        persistent_approval_allowed=True,
    ))
    store = PermissionStore(tmp_path / "permissions.json")
    store.allow_tool("docs.search")
    store.deny_tool("docs.search")
    executor = ToolExecutor(registry, permission_store=store)

    with pytest.raises(ToolRuntimeError, match="persistent permission"):
        executor.execute(ToolCall("p3", "docs.search", {}), approved=True)
    assert executor.audit_log[-1].status == "denied"


def test_persistent_server_deny_applies_to_namespaced_tools(tmp_path):
    from stratagem_model.permission_store import PermissionStore

    registry = ToolRegistry()
    registry.register(ToolDefinition(
        "docs.search", {"type": "object"}, lambda args: {"ok": True},
        persistent_approval_allowed=True,
    ))
    store = PermissionStore(tmp_path / "permissions.json")
    store.deny_server("docs")
    executor = ToolExecutor(registry, permission_store=store)

    with pytest.raises(ToolRuntimeError, match="persistent permission"):
        executor.execute(ToolCall("p4", "docs.search", {}), approved=True)

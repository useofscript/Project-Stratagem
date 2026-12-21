import json

import pytest

from stratagem_model.permission_store import PermissionStore, PermissionStoreError


def test_tool_and_server_decisions_persist_and_tool_scope_wins(tmp_path):
    path = tmp_path / "permissions.json"
    store = PermissionStore(path)
    store.allow_server("docs")
    store.deny_tool("docs.delete")
    assert store.decision_for("docs.search") == "allow"
    assert store.decision_for("docs.delete") == "deny"

    reloaded = PermissionStore(path)
    assert reloaded.decision_for("docs.search") == "allow"
    assert reloaded.decision_for("docs.delete") == "deny"


def test_temporary_permission_expires(tmp_path):
    store = PermissionStore(tmp_path / "permissions.json")
    store.allow_tool("docs.search", ttl_seconds=60)
    record = store.list_records()[0]
    assert store.decision_for("docs.search", now=record["expires_at"] - 1) == "allow"
    assert store.decision_for("docs.search", now=record["expires_at"] + 1) is None
    assert store.list_records() == []


def test_revoke_and_clear_remove_permissions(tmp_path):
    store = PermissionStore(tmp_path / "permissions.json")
    store.deny_server("docs")
    assert store.revoke("server", "docs") is True
    assert store.revoke("server", "docs") is False
    store.allow_tool("code.read")
    store.clear()
    assert store.list_records() == []


def test_corrupt_store_fails_closed(tmp_path):
    path = tmp_path / "permissions.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(PermissionStoreError, match="cannot be read or parsed"):
        PermissionStore(path)


def test_invalid_permission_values_are_rejected(tmp_path):
    store = PermissionStore(tmp_path / "permissions.json")
    with pytest.raises(PermissionStoreError, match="decision"):
        store.set("tool", "docs.search", "maybe")
    with pytest.raises(PermissionStoreError, match="ttl_seconds"):
        store.allow_tool("docs.search", ttl_seconds=0)


def test_failed_write_rolls_back_in_memory_state(tmp_path, monkeypatch):
    store = PermissionStore(tmp_path / "permissions.json")

    def fail_write():
        raise PermissionStoreError("write failed")

    monkeypatch.setattr(store, "_write_locked", fail_write)
    with pytest.raises(PermissionStoreError):
        store.allow_tool("docs.search")
    assert store.decision_for("docs.search") is None



def test_boolean_store_version_is_rejected(tmp_path):
    path = tmp_path / "permissions.json"
    path.write_text(json.dumps({"version": True, "records": []}), encoding="utf-8")
    with pytest.raises(PermissionStoreError, match="unsupported or invalid format"):
        PermissionStore(path)

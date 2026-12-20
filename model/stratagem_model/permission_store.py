"""Local persistent permission decisions for Stratagem tool execution.

The store contains only policy metadata, never tool arguments or results.
Allow decisions are inert unless the registered ToolDefinition explicitly
opts into persistent grants. Deny decisions always take precedence.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any


class PermissionStoreError(RuntimeError):
    """Permission data is invalid, corrupt, or could not be persisted."""


class PermissionStore:
    """Atomic, versioned JSON permission store for tool and server scopes."""

    VERSION = 1
    DECISIONS = frozenset({"allow", "deny"})

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._load()

    @staticmethod
    def _validate_scope(scope: str, name: str) -> None:
        if not isinstance(scope, str) or scope not in {"tool", "server"}:
            raise PermissionStoreError("permission scope must be 'tool' or 'server'")
        if not isinstance(name, str) or not name or name.strip() != name:
            raise PermissionStoreError("permission name must be a non-empty trimmed string")
        if len(name) > 256 or any(ord(char) < 32 for char in name):
            raise PermissionStoreError("permission name contains invalid characters")

    def _load(self) -> None:
        with self._lock:
            if not self.path.exists():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise PermissionStoreError("permission store cannot be read or parsed") from exc
            if (
                not isinstance(raw, dict)
                or type(raw.get("version")) is not int
                or raw.get("version") != self.VERSION
                or not isinstance(raw.get("records"), list)
            ):
                raise PermissionStoreError("permission store has an unsupported or invalid format")
            loaded: dict[tuple[str, str], dict[str, Any]] = {}
            for record in raw["records"]:
                if not isinstance(record, dict):
                    raise PermissionStoreError("permission store contains a malformed record")
                scope, name, decision = record.get("scope"), record.get("name"), record.get("decision")
                self._validate_scope(scope, name)
                if not isinstance(decision, str) or decision not in self.DECISIONS:
                    raise PermissionStoreError("permission store contains an invalid decision")
                expires_at = record.get("expires_at")
                if expires_at is not None and (
                    isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
                    or not math.isfinite(float(expires_at)) or not float(expires_at) > 0
                ):
                    raise PermissionStoreError("permission store contains an invalid expiry")
                key = (scope, name)
                if key in loaded:
                    raise PermissionStoreError("permission store contains duplicate records")
                loaded[key] = {"scope": scope, "name": name, "decision": decision, "expires_at": expires_at}
            self._records = loaded
            self._prune_expired_locked(time.time(), persist=False)

    def _prune_expired_locked(self, now: float, *, persist: bool) -> bool:
        expired = [
            key for key, record in self._records.items()
            if record["expires_at"] is not None and record["expires_at"] <= now
        ]
        if not expired:
            return False
        for key in expired:
            del self._records[key]
        if persist:
            self._write_locked()
        return True

    def _write_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.VERSION,
            "records": sorted(self._records.values(), key=lambda item: (item["scope"], item["name"])),
        }
        temporary: str | None = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.replace(temporary, self.path)
            temporary = None
            if os.name == "posix":
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
        except (OSError, TypeError, ValueError) as exc:
            raise PermissionStoreError("permission store could not be written atomically") from exc
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def set(self, scope: str, name: str, decision: str, *, ttl_seconds: float | None = None) -> None:
        self._validate_scope(scope, name)
        if not isinstance(decision, str) or decision not in self.DECISIONS:
            raise PermissionStoreError("decision must be 'allow' or 'deny'")
        if ttl_seconds is not None and (
            isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float))
            or ttl_seconds <= 0 or not float(ttl_seconds) < float("inf")
        ):
            raise PermissionStoreError("ttl_seconds must be a finite positive number")
        expires_at = time.time() + ttl_seconds if ttl_seconds is not None else None
        with self._lock:
            key = (scope, name)
            previous = self._records.get(key)
            self._records[key] = {
                "scope": scope, "name": name, "decision": decision, "expires_at": expires_at
            }
            try:
                self._write_locked()
            except PermissionStoreError:
                if previous is None:
                    self._records.pop(key, None)
                else:
                    self._records[key] = previous
                raise

    def allow_tool(self, tool_name: str, *, ttl_seconds: float | None = None) -> None:
        self.set("tool", tool_name, "allow", ttl_seconds=ttl_seconds)

    def deny_tool(self, tool_name: str, *, ttl_seconds: float | None = None) -> None:
        self.set("tool", tool_name, "deny", ttl_seconds=ttl_seconds)

    def allow_server(self, server_id: str, *, ttl_seconds: float | None = None) -> None:
        self.set("server", server_id, "allow", ttl_seconds=ttl_seconds)

    def deny_server(self, server_id: str, *, ttl_seconds: float | None = None) -> None:
        self.set("server", server_id, "deny", ttl_seconds=ttl_seconds)

    def revoke(self, scope: str, name: str) -> bool:
        self._validate_scope(scope, name)
        with self._lock:
            key = (scope, name)
            previous = self._records.pop(key, None)
            if previous is None:
                return False
            try:
                self._write_locked()
            except PermissionStoreError:
                self._records[key] = previous
                raise
            return True

    def decision_for(self, tool_name: str, *, now: float | None = None) -> str | None:
        """Return tool-level decision first, then namespaced server decision."""
        self._validate_scope("tool", tool_name)
        current = time.time() if now is None else now
        if isinstance(current, bool) or not isinstance(current, (int, float)) or not math.isfinite(float(current)):
            raise PermissionStoreError("permission lookup time must be a finite number")
        with self._lock:
            self._prune_expired_locked(current, persist=True)
            exact = self._records.get(("tool", tool_name))
            if exact is not None:
                return exact["decision"]
            server_id = tool_name.split(".", 1)[0] if "." in tool_name else None
            if server_id:
                server = self._records.get(("server", server_id))
                if server is not None:
                    return server["decision"]
            return None

    def list_records(self) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_expired_locked(time.time(), persist=True)
            return [
                dict(record)
                for record in sorted(self._records.values(), key=lambda item: (item["scope"], item["name"]))
            ]

    def clear(self) -> None:
        with self._lock:
            previous = self._records
            self._records = {}
            try:
                self._write_locked()
            except PermissionStoreError:
                self._records = previous
                raise

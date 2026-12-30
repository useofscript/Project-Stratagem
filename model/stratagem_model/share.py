"""Letting other apps use Stratagem: roleplay front ends, chat sites, scripts.

The chat server can open a second address just for other apps (``--share-port``).
It speaks the same OpenAI-style API, with a few differences that such apps
expect:

- Every request needs the share key, sent as ``Authorization: Bearer <key>``
  (or ``X-API-Key: <key>``). There is no way to turn this off.
- Browser sites can call it (CORS), answering the browser's preflight check.
- Any model name is accepted (apps often send their own default, such as
  ``gpt-3.5-turbo``); Stratagem is the only model.
- Messages are tidied the way roleplay apps send them: a ``developer`` role is
  read as ``system``, a speaker's ``name`` goes in front of their words, and
  empty messages are skipped.

It listens on this PC only (127.0.0.1) unless asked for another address.
Making it reachable from the internet is up to the person running it; see
docs/SHARING.md.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Any, Mapping

LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
MIN_KEY_CHARS = 16


@dataclass(frozen=True)
class ShareOptions:
    key: str
    cors_origins: tuple[str, ...] = ("*",)

    def __post_init__(self) -> None:
        if len(self.key) < MIN_KEY_CHARS:
            raise ValueError(f"the share key must be at least {MIN_KEY_CHARS} characters")


def key_ok(headers: Mapping[str, str], key: str) -> bool:
    """True when the request carries the share key (compared in constant time)."""
    sent = headers.get("Authorization", "") or ""
    if sent.lower().startswith("bearer "):
        sent = sent[7:].strip()
    else:
        sent = (headers.get("X-API-Key", "") or "").strip()
    return bool(sent) and hmac.compare_digest(sent.encode("utf-8"), key.encode("utf-8"))


def cors_headers(origin: str | None, allowed: tuple[str, ...]) -> dict[str, str]:
    """Headers that let a browser site call the API, or none if the site isn't allowed."""
    if "*" in allowed:
        allow = "*"
    elif origin and origin in allowed:
        allow = origin
    else:
        return {}
    headers = {
        "Access-Control-Allow-Origin": allow,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, X-API-Key, Accept",
        "Access-Control-Max-Age": "600",
    }
    if allow != "*":
        headers["Vary"] = "Origin"
    return headers


def parse_origins(text: str | None) -> tuple[str, ...]:
    """``*`` or a comma-separated list of sites, like ``https://example.com``."""
    items = tuple(item.strip().rstrip("/") for item in (text or "*").split(",") if item.strip())
    return items or ("*",)


def normalize_messages(messages: Any) -> Any:
    """Messages as roleplay apps send them, in the form the chat server reads.

    Anything that isn't a list of objects is returned as it is, so the server's
    own checks report the problem.
    """
    if not isinstance(messages, list):
        return messages
    tidy: list[Any] = []
    for message in messages:
        if not isinstance(message, dict):
            tidy.append(message)
            continue
        message = dict(message)
        if message.get("role") == "developer":
            message["role"] = "system"
        content = message.get("content")
        if isinstance(content, str):
            if not content.strip() and not message.get("tool_calls"):
                continue  # e.g. an empty assistant "prefill"
            name = message.pop("name", None)
            if isinstance(name, str) and name.strip() and message.get("role") in {"user", "assistant"}:
                speaker = name.strip()
                if not content.lstrip().startswith(speaker + ":"):
                    message["content"] = f"{speaker}: {content}"
        else:
            message.pop("name", None)
        tidy.append(message)
    return tidy

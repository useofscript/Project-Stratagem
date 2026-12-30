"""The one chat format that training, the chat server and the desktop app share.

A conversation is a start token, then each message as a role tag on its own
line, its text and an end token::

    <start>\\n<system>\\nYou are Stratagem.<end>\\n<user>\\nWhat is 2+2?<end>\\n<assistant>\\n4<end>

Tool use
--------
When tools are offered, their list is added to the system message
(``render_tools``). An assistant turn then starts with ``\\n<assistant`` and
the model itself picks how it goes on:

- ``>\\n`` and plain text: an answer;
- ``_tool_call>\\n`` and one line of JSON: a request to run tools, for
  example ``{"tool_calls":[{"arguments":{"expression":"2+3"},"name":"calculator"}]}``.

The host runs the tool (after asking the user when its permission says so)
and adds the result as a ``tool`` message. Because those few characters after
``\\n<assistant`` are trained on, the choice between answering and calling a
tool is learned like any other text.

Uses only the standard library.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

ASSISTANT_OPEN = "\n<assistant"
TEXT_TAIL = ">\n"
CALL_TAIL = "_tool_call>\n"
MAX_TOOL_DESCRIPTION = 60
TOOLS_HEADER = "Tools you can call:"
# System-message sections the desktop app adds (auto compact and chat memory).
MEMORY_HEADER = "Notes for this chat:"
SUMMARY_HEADER = "Earlier in this chat:"
# What the app found in the user's folders, chats and notes before answering (lookup_practice.py).
LOOKUP_HEADER = "Found in your files and chats:"
BUILTIN_TOOLS_FILE = Path(__file__).with_name("builtin_tools.json")


def builtin_tools() -> list[dict[str, Any]]:
    """Tools the desktop app always offers (the same list it reads from builtin_tools.json)."""
    return json.loads(BUILTIN_TOOLS_FILE.read_text(encoding="utf-8"))


def role_header(role: str) -> str:
    return f"\n<{role}>\n"


def _function(tool: Any) -> dict[str, Any]:
    """Accept OpenAI-style ``{"type":"function","function":{...}}`` or a bare ``{name, ...}``."""
    if not isinstance(tool, dict):
        raise ValueError("each tool must be an object")
    function = tool.get("function") if tool.get("type") == "function" else tool
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"].strip():
        raise ValueError("each tool needs a name")
    return function


def tool_line(tool: Any) -> str:
    """``- name(arg1, arg2): short description`` for one tool."""
    function = _function(tool)
    parameters = function.get("parameters") or function.get("input_schema") or {}
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    arguments = ", ".join(properties) if isinstance(properties, dict) else ""
    description = " ".join(str(function.get("description") or "").split())
    if len(description) > MAX_TOOL_DESCRIPTION:
        description = description[: MAX_TOOL_DESCRIPTION - 3].rstrip() + "..."
    line = f"- {function['name'].strip()}({arguments})"
    return f"{line}: {description}" if description else line


def render_tools(tools: list[Any]) -> str:
    return "\n".join([TOOLS_HEADER, *(tool_line(tool) for tool in tools)])


def tool_names(tools: list[Any]) -> set[str]:
    return {_function(tool)["name"].strip() for tool in tools}


def add_tools(messages: list[dict[str, Any]], tools: list[Any] | None) -> list[dict[str, Any]]:
    """The messages with the tool list added to (or as) the system message."""
    if not tools:
        return list(messages)
    listing = render_tools(tools)
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        return [{**messages[0], "content": messages[0]["content"].rstrip() + "\n" + listing}, *messages[1:]]
    return [{"role": "system", "content": listing}, *messages]


def normalize_calls(calls: Any) -> list[dict[str, Any]]:
    """Tool calls as ``[{"name", "arguments": {...}}]`` from Stratagem's or OpenAI's shape."""
    if not isinstance(calls, list) or not calls:
        raise ValueError("tool_calls must be a non-empty array")
    result = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            raise ValueError(f"tool call {index} must be an object")
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name, arguments = function.get("name"), function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise ValueError(f"tool call {index} arguments are not valid JSON") from exc
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tool call {index} needs a name")
        if not isinstance(arguments, dict):
            raise ValueError(f"tool call {index} arguments must be an object")
        result.append({"name": name.strip(), "arguments": arguments})
    return result


def call_body(calls: Any) -> str:
    """The JSON line the model writes for a tool call (ids are left out to save context)."""
    return json.dumps({"tool_calls": normalize_calls(calls)}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def parse_reply(text: str) -> tuple[str, Any]:
    """What a generated assistant turn (after ``\\n<assistant``) is.

    Returns ``("text", answer)`` or ``("tool_calls", [{name, arguments}])``.
    Anything that isn't a well-formed call is treated as text, so a broken
    call never runs a tool.
    """
    if text.startswith(CALL_TAIL):
        body = text[len(CALL_TAIL):].strip()
        try:
            data = json.loads(body.splitlines()[0] if body else "")
            return "tool_calls", normalize_calls(data.get("tool_calls") if isinstance(data, dict) else None)
        except (ValueError, json.JSONDecodeError, IndexError):
            return "text", body
    if text.startswith(TEXT_TAIL):
        return "text", text[len(TEXT_TAIL):]
    if text.startswith(">"):
        return "text", text[1:].lstrip("\n")
    return "text", text


# How the server tells the model its tool call couldn't be used, before it tries again.
RETRY_NOTE = ("That tool call couldn't be used: {problem}. Write the call again as one line of JSON, "
              "or answer in words.")


def call_problem(text: str, tools: list[Any]) -> tuple[str, bool] | None:
    """Why a generated tool call (``text`` after ``\\n<assistant``) can't be used.

    Returns ``None`` for a usable call or for an answer in words, otherwise
    ``(problem, fatal)``: a fatal problem (broken JSON, a tool that wasn't
    offered) means the call can't run at all; a missing required argument
    isn't fatal, because the tool itself can answer with what's missing.
    """
    if not text.startswith(CALL_TAIL):
        return None
    body = text[len(CALL_TAIL):].strip()
    line = body.splitlines()[0].strip() if body else ""
    if not line:
        return "the call was empty", True
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        return f"it isn't valid JSON ({exc.msg} at character {exc.pos + 1})", True
    try:
        calls = normalize_calls(data.get("tool_calls") if isinstance(data, dict) else None)
    except ValueError as exc:
        return str(exc), True
    functions = {}
    for tool in tools or []:
        function = _function(tool)
        functions[function["name"].strip()] = function
    for call in calls:
        function = functions.get(call["name"])
        if function is None:
            known = ", ".join(sorted(functions)) or "none"
            return f'there is no tool called "{call["name"]}" (the tools are: {known})', True
        parameters = function.get("parameters") if isinstance(function.get("parameters"), dict) else {}
        required = [name for name in parameters.get("required") or [] if isinstance(name, str)]
        missing = [name for name in required if name not in call["arguments"]]
        if missing:
            return f'{call["name"]} needs {", ".join(missing)}', False
    return None


FIND_TOOLS = "find_tools"
_TOOL_LINE = re.compile(r"^- ([A-Za-z0-9_.\-]+)\(([^()]*)\)(?::\s*(.*))?$")


def _call_names(message: dict[str, Any]) -> list[tuple[str | None, str]]:
    """``(id, name)`` of each call in an assistant message, in Stratagem's or OpenAI's shape."""
    found = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name = function.get("name")
        if isinstance(name, str):
            found.append((call.get("id") if isinstance(call.get("id"), str) else None, name.strip()))
    return found


def found_tools(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tools that ``find_tools`` listed earlier in the conversation.

    The desktop app offers only ``find_tools`` and ``remember`` up front; the
    model then calls the tool it found. Such a call is usable even though the
    found tool isn't in the request's tool list. Only lines from a
    ``find_tools`` result count (``- name(args): description``), so a file or
    web page that merely looks like a tool list doesn't. The app still checks
    every call against its own catalog and permissions before running it.
    """
    tools: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str | None, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            pending = _call_names(message)
            continue
        if role != "tool" or not pending:
            continue
        call_id = message.get("tool_call_id")
        index = next((i for i, (cid, _) in enumerate(pending) if call_id and cid == call_id), 0)
        _, name = pending.pop(index)
        content = message.get("content")
        if name != FIND_TOOLS or not isinstance(content, str):
            continue
        for line in content.splitlines():
            match = _TOOL_LINE.match(line.strip())
            if match:
                arguments = [part.strip() for part in match.group(2).split(",") if part.strip()]
                tools[match.group(1)] = {"name": match.group(1), "description": match.group(3) or "",
                                         "parameters": {"properties": {argument: {} for argument in arguments}}}
    return list(tools.values())


def retry_messages(messages: list[dict[str, Any]], problem: str) -> list[dict[str, Any]]:
    """The conversation for another try, with a note on what was wrong."""
    return [*messages, {"role": "system", "content": RETRY_NOTE.format(problem=problem)}]


class ReplyRouter:
    """Streams an assistant turn that starts right after ``\\n<assistant``.

    Holds back the first characters until it is clear whether the model is
    answering (then passes the answer on as it is written) or calling a tool
    (then passes nothing; the caller reads ``parse_reply`` at the end).
    """

    def __init__(self, on_text: Callable[[str], None] | None) -> None:
        self.on_text = on_text
        self.text = ""
        self.mode: str | None = None
        self._sent = 0

    def feed(self, delta: str) -> None:
        self.text += delta
        if self.mode is None:
            text = self.text
            if text.startswith(CALL_TAIL):
                self.mode = "tool_calls"
                return
            if text.startswith(TEXT_TAIL):
                self.mode, self._sent = "text", len(TEXT_TAIL)
            elif CALL_TAIL.startswith(text) or TEXT_TAIL.startswith(text):
                return  # not clear yet
            else:
                self.mode, self._sent = "text", (1 if text.startswith(">") else 0)
        if self.mode == "text" and self.on_text is not None and len(self.text) > self._sent:
            self.on_text(self.text[self._sent:])
            self._sent = len(self.text)

    def finish(self, emit: bool = True) -> tuple[str, Any]:
        """The reply's kind and value. With ``emit=False`` nothing held back is streamed."""
        kind, value = parse_reply(self.text)
        if emit and kind == "text" and self.mode != "text" and self.on_text is not None and value:
            self.on_text(value)  # held back while it looked like a tool call
        return kind, value

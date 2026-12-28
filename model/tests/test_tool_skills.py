import json
import os
import shutil
import subprocess
import random
import re
from pathlib import Path

import pytest

from stratagem_model import chat_format, tool_skills
from stratagem_model.math_data import is_held_out
from stratagem_model.report_card import drop_leaks
from stratagem_model.sft import encode_messages
from stratagem_model.tokenizer import ByteTokenizer

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def records():
    # As chat_data builds them: the report card's held-out maths is left out.
    return tool_skills.generate(800, context=4096, seed=7, is_held_out=is_held_out)


def test_generates_the_asked_count_and_is_repeatable(records):
    assert len(records) == 800
    assert tool_skills.generate(50, context=4096, seed=7, is_held_out=is_held_out) == records[:50]
    kinds = {record["metadata"]["source"].split(": ")[1] for record in records}
    assert kinds == {maker.__name__ for maker, _ in tool_skills.MAKERS}


def test_every_chat_encodes_fits_and_offers_only_find_tools_and_remember(records):
    for record in records:
        ids, _ = encode_messages(record["messages"], ByteTokenizer(), 4096)
        assert len(ids) <= 4097
        system = record["messages"][0]["content"]
        listing = system[system.index(chat_format.TOOLS_HEADER):].splitlines()
        assert listing[1:] == [chat_format.tool_line(tool) for tool in tool_skills.OFFERED]
        assert record["metadata"]["license"] == tool_skills.LICENSE


def _found(messages):
    """Tools listed in find_tools results so far (the chat server allows calling them)."""
    names, last = set(), None
    for message in messages:
        if message.get("tool_calls"):
            last = message["tool_calls"][0]["name"]
        elif message["role"] == "tool" and last == "find_tools":
            names |= set(re.findall(r"^- ([a-z_]+)\(", message["content"], re.M))
    return names


def test_every_call_is_offered_or_was_found_first(records):
    offered = {tool["name"] for tool in tool_skills.OFFERED}
    for record in records:
        messages = record["messages"]
        for index, message in enumerate(messages):
            for call in message.get("tool_calls") or []:
                assert call["name"] in offered | _found(messages[:index]), (call, messages)


def test_at_most_four_tool_steps_per_question(records):
    for record in records:
        assert max(tool_skills.tool_steps_per_question(record["messages"]), default=0) <= 4


def test_program_outputs_are_what_python_prints(records):
    checked = 0
    for record in records:
        messages = record["messages"]
        for call, result in zip(messages, messages[1:]):
            calls = call.get("tool_calls") or []
            if calls and calls[0]["name"] == "run_python" and "open(" not in calls[0]["arguments"]["code"] \
                    and "urllib" not in calls[0]["arguments"]["code"] and "os.remove" not in calls[0]["arguments"]["code"]:
                assert result["role"] == "tool"
                if result["content"] != tool_skills.SAID_NO_CODE:
                    assert tool_skills.run_program(calls[0]["arguments"]["code"]) == result["content"]
                    checked += 1
    assert checked > 300


def test_every_template_program_runs_and_every_bug_fails_then_works():
    rng = random.Random(3)
    for program in tool_skills.PROGRAMS:
        for _ in range(30):
            try:
                question, code, answer = program(rng)
            except ValueError:
                continue
            output = tool_skills.run_program(code)
            assert not output.startswith("It stopped"), (code, output)
            assert answer(output)
    for bug in tool_skills.BUGS:
        for _ in range(10):
            _, broken, fixed, answer = bug(rng)
            assert tool_skills.run_program(broken).startswith("It stopped with an error (exit code 1).\nTraceback")
            output = tool_skills.run_program(fixed)
            assert not output.startswith("It stopped") and answer(output)


def test_run_program_looks_like_the_app():
    assert tool_skills.run_program("pass") == "(it printed nothing)"
    assert tool_skills.run_program("print('hi')\n") == "hi"
    error = tool_skills.run_program("x = 1\nprint(y)")
    assert error.splitlines()[:3] == ["It stopped with an error (exit code 1).", "Traceback (most recent call last):",
                                      '  File "program.py", line 2, in <module>']
    assert "NameError" in error.splitlines()[-1]
    long = tool_skills.run_program("print('a' * 4000)")
    assert long.endswith("(cut: the output was longer than 3000 characters)")


def test_find_tools_matches_the_apps_search():
    # The same cases as src/tools.rs: the sandbox is only found once it is listed.
    builtins = [tool for tool in chat_format.builtin_tools() if tool["name"] in ("calculator", "get_time")]
    assert tool_skills.find_tools("run python code", builtins) == "No matching tools."
    assert tool_skills.find_tools("run python code", builtins + [tool_skills.RUN_PYTHON]) == \
        "- run_python(code): Run a short Python program and see what it prints."
    assert tool_skills.find_tools("remember earlier chat", builtins + [tool_skills.SEARCH_MEMORY]).startswith(
        "- search_memory(query): ")
    assert tool_skills._words("Tools, files_and THE cats") == ["tool", "file", "and", "the", "cat"]


def test_tool_descriptions_match_the_desktop_app():
    sandbox, recall, tools = (REPO / "src" / "sandbox.rs", REPO / "src" / "recall.rs", REPO / "src" / "tools.rs")
    if not sandbox.exists():
        pytest.skip("the app's source isn't next to the model")
    for path, tool in ((sandbox, tool_skills.RUN_PYTHON), (sandbox, tool_skills.RUN_SHELL), (recall, tool_skills.SEARCH_MEMORY)):
        text = path.read_text(encoding="utf-8")
        assert f'"{tool["name"]}"' in text and f'"{tool["description"]}"' in text
        assert f'"{tool_skills.KEYWORDS[tool["name"]]}"' in text
    app = tools.read_text(encoding="utf-8")
    for name in ("calculator", "get_time"):
        assert f'"{name}" => "{tool_skills.KEYWORDS[name]}"' in app
    assert f"const MAX_FOUND: usize = {tool_skills.MAX_FOUND};" in app
    chat_ui = (REPO / "src" / "chat_ui.rs").read_text(encoding="utf-8")
    for text in (tool_skills.SAID_NO_CODE, tool_skills.SAID_NO_TOOL, tool_skills.NOT_ALLOWED):
        assert json.dumps(text) in chat_ui
    assert json.dumps(tool_skills.NOTHING_FOUND) in recall.read_text(encoding="utf-8")
    assert f"MAX_TOOL_ROUNDS: u32 = {tool_skills.MAX_TOOL_STEPS};" in chat_ui


def test_retry_notes_are_the_servers_own(records):
    notes = [message["content"] for record in records for message in record["messages"]
             if message["role"] == "system" and message["content"].startswith("That tool call couldn't be used")]
    assert len(notes) > 50
    pattern = re.escape(chat_format.RETRY_NOTE).replace(re.escape("{problem}"), ".+")
    assert all(re.fullmatch(pattern, note) for note in notes)


def test_no_after_a_no_and_no_report_card_questions(records):
    for record in records:
        messages = record["messages"]
        for index, message in enumerate(messages[:-1]):
            if message["role"] == "tool" and message["content"] in (tool_skills.SAID_NO_CODE, tool_skills.SAID_NO_TOOL,
                                                                     tool_skills.NOT_ALLOWED):
                assert "content" in messages[index + 1] and "tool_calls" not in messages[index + 1], \
                    "after a no it answers in words instead of trying again"
    kept, dropped = drop_leaks(records)
    assert dropped == 0 and len(kept) == len(records)
    assert not any(is_held_out(tool_skills.texts(record["messages"])) for record in records)
    flagged = tool_skills.generate(20, context=4096, seed=7, is_held_out=lambda texts: True)
    assert flagged == []


@pytest.mark.skipif(shutil.which("sh") is None or os.name == "nt", reason="needs a POSIX shell")
def test_shell_outputs_match_a_real_shell(tmp_path):
    # The container runs dash with GNU coreutils and LANG=C.UTF-8; so does a Debian or Ubuntu sh.
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(tmp_path)}
    rng = random.Random(11)
    checked = 0
    for make in tool_skills.SHELL_JOBS:
        for attempt in range(12):
            try:
                job = make(rng)
            except ValueError:
                continue
            if make is tool_skills.s_not_installed and shutil.which(job["command"].split()[0]):
                continue  # installed on this machine, unlike in the container
            folder = tmp_path / f"{make.__name__}-{attempt}"
            folder.mkdir()
            for name, text in (job.get("files") or {}).items():
                (folder / name).write_text(text, encoding="utf-8")
            done = subprocess.run(["sh", "-c", job["command"]], cwd=folder, env=env, capture_output=True, text=True)
            real = tool_skills.shell_result(done.stdout + done.stderr, done.returncode)
            assert real == tool_skills.shell_result(job["output"], job.get("code", 0)), (job["command"], real)
            checked += 1
    assert checked > 80


def test_shell_writes_only_when_asked(records):
    for record in records:
        for message in record["messages"]:
            for call in message.get("tool_calls") or []:
                if call["name"] == "run_shell" and ">" in call["arguments"]["command"]:
                    question = next(m["content"] for m in record["messages"] if m["role"] == "user")
                    assert "Save" in question or "write" in question, question

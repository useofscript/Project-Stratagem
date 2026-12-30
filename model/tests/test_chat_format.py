import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
import torch

from stratagem_model import chat_format, serve
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.tokenizer import ByteTokenizer

CALC = {"type": "function", "function": {"name": "calculator", "description": "Work out a sum.",
                                         "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}}}}
CLOCK = {"name": "get_time", "description": "The time now, " + "very " * 30 + "long description"}


def test_render_tools_is_short_and_lists_arguments():
    text = chat_format.render_tools([CALC, CLOCK])
    lines = text.splitlines()
    assert lines[0] == chat_format.TOOLS_HEADER
    assert lines[1] == "- calculator(expression): Work out a sum."
    assert lines[2].startswith("- get_time(): The time now") and lines[2].endswith("...")
    assert len(lines[2]) <= len("- get_time(): ") + chat_format.MAX_TOOL_DESCRIPTION


def test_add_tools_joins_the_system_message():
    joined = chat_format.add_tools([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], [CALC])
    assert joined[0]["content"].startswith("Be brief.\nTools you can call:")
    added = chat_format.add_tools([{"role": "user", "content": "Hi"}], [CALC])
    assert added[0]["role"] == "system" and len(added) == 2


def test_parse_reply_reads_answers_and_calls_and_never_runs_broken_calls():
    assert chat_format.parse_reply(">\nHello") == ("text", "Hello")
    body = chat_format.call_body([{"id": "x", "name": "calculator", "arguments": {"expression": "2+3"}}])
    assert body == '{"tool_calls":[{"arguments":{"expression":"2+3"},"name":"calculator"}]}'
    assert chat_format.parse_reply(chat_format.CALL_TAIL + body) == (
        "tool_calls", [{"name": "calculator", "arguments": {"expression": "2+3"}}])
    assert chat_format.parse_reply(chat_format.CALL_TAIL + '{"tool_calls":[{"name":') [0] == "text"
    openai = [{"id": "1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "1"}'}}]
    assert chat_format.normalize_calls(openai) == [{"name": "calculator", "arguments": {"expression": "1"}}]


@pytest.mark.parametrize("pieces,streamed,kind", [
    ([">", "\n", "Hel", "lo"], "Hello", "text"),
    (["_tool", "_call>\n", '{"tool_calls":[{"arguments":{},"name":"get_time"}]}'], "", "tool_calls"),
    (["Plain", " text"], "Plain text", "text"),
    (["_tool_call>\n", "not json"], "not json", "text"),
])
def test_router_streams_answers_and_holds_back_calls(pieces, streamed, kind):
    out = []
    router = chat_format.ReplyRouter(out.append)
    for piece in pieces:
        router.feed(piece)
    assert router.finish()[0] == kind
    assert "".join(out) == streamed


def test_prompt_with_tools_lets_the_model_choose():
    tokenizer = ByteTokenizer()
    history = [{"role": "user", "content": "2+3?"},
               {"role": "assistant", "content": None,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "calculator", "arguments": '{"expression":"2+3"}'}}]},
               {"role": "tool", "tool_call_id": "c", "content": "5"}]
    text = tokenizer.decode(serve.encode_chat_prompt(history, tokenizer, tools=[CALC]))
    assert text.startswith("\n<system>\nTools you can call:\n- calculator(expression)")
    assert '\n<assistant_tool_call>\n{"tool_calls":[{"arguments":{"expression":"2+3"},"name":"calculator"}]}' in text
    assert "\n<tool>\n5" in text
    assert text.endswith("\n<assistant") and not text.endswith("\n<assistant>\n")


def _fake_sampler(output):
    def sample(model, tokenizer, input_ids, *, max_tokens, temperature, on_token=None, sampling=None):
        for char in output:
            if on_token:
                on_token(char)
        return output, len(input_ids), len(output)
    return sample


def _model():
    torch.manual_seed(0)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=256, d_model=16, n_heads=2, n_layers=1))


def test_generate_reply_returns_calls_only_for_offered_tools(monkeypatch):
    call = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{"expression":"2+3"},"name":"calculator"}]}'
    monkeypatch.setattr(serve, "_sample", _fake_sampler(call))
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "2+3?"}], [CALC])
    assert reply["tool_calls"] == [{"name": "calculator", "arguments": {"expression": "2+3"}}]
    assert reply["content"] is None
    shown = []
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "2+3?"}], [CLOCK],
                                 on_token=shown.append)
    assert reply["tool_calls"] is None and "isn't available: calculator" in reply["content"]
    assert "".join(shown) == reply["content"]


def test_http_returns_openai_tool_calls(monkeypatch):
    call = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{},"name":"get_time"}]}'
    monkeypatch.setattr(serve, "_sample", _fake_sampler(call))
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(_model(), ByteTokenizer(), threading.Lock(), ""))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    try:
        def post(stream):
            body = json.dumps({"messages": [{"role": "user", "content": "Time?"}], "tools": [CLOCK],
                               "stream": stream}).encode()
            request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(request) as response:
                return response.read().decode()
        result = json.loads(post(False))["choices"][0]
        assert result["finish_reason"] == "tool_calls"
        assert result["message"]["tool_calls"][0]["function"] == {"name": "get_time", "arguments": "{}"}
        events = [json.loads(line[6:]) for line in post(True).splitlines() if line.startswith("data: {")]
        deltas = [e["choices"][0] for e in events]
        assert any("tool_calls" in d["delta"] for d in deltas)
        assert deltas[-1]["finish_reason"] == "tool_calls"
        assert not any(d["delta"].get("content") for d in deltas)
    finally:
        server.shutdown()


def _sequence_sampler(outputs, seen):
    """Answers with each output in turn and records each prompt and temperature."""
    queue = list(outputs)

    def sample(model, tokenizer, input_ids, *, max_tokens, temperature, on_token=None, sampling=None):
        output = queue.pop(0) if len(queue) > 1 else queue[0]
        seen.append((tokenizer.decode(input_ids), temperature))
        for char in output:
            if on_token:
                on_token(char)
        return output, len(input_ids), len(output)
    return sample


GOOD_CALL = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{"expression":"2+3"},"name":"calculator"}]}'
BROKEN_CALL = chat_format.CALL_TAIL + '{"tool_calls":[{"name":"calculator","arguments":{"expression":'


def test_call_problem_names_what_is_wrong():
    assert chat_format.call_problem(">\nHello", [CALC]) is None
    assert chat_format.call_problem(GOOD_CALL, [CALC]) is None
    problem, fatal = chat_format.call_problem(BROKEN_CALL, [CALC])
    assert fatal and problem.startswith("it isn't valid JSON")
    assert chat_format.call_problem(chat_format.CALL_TAIL, [CALC]) == ("the call was empty", True)
    assert chat_format.call_problem(chat_format.CALL_TAIL + '{"tool_calls":[]}', [CALC])[1]
    problem, fatal = chat_format.call_problem(chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{},"name":"weather"}]}',
                                              [CALC, CLOCK])
    assert fatal and problem == 'there is no tool called "weather" (the tools are: calculator, get_time)'
    problem, fatal = chat_format.call_problem(chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{},"name":"calculator"}]}',
                                              chat_format.builtin_tools())
    assert (problem, fatal) == ("calculator needs expression", False)


def test_broken_call_is_retried_with_a_note_and_never_shown(monkeypatch):
    seen, shown = [], []
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([BROKEN_CALL, GOOD_CALL], seen))
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "2+3?"}], [CALC],
                                 temperature=0.8, on_token=shown.append)
    assert reply["tool_calls"] == [{"name": "calculator", "arguments": {"expression": "2+3"}}]
    assert reply["call_retries"] == 1 and shown == []
    assert "couldn't be used: it isn't valid JSON" not in seen[0][0]
    assert "That tool call couldn't be used: it isn't valid JSON" in seen[1][0]
    assert seen[1][1] < seen[0][1], "the second try is less random"
    assert reply["completion_tokens"] == len(BROKEN_CALL) + len(GOOD_CALL)


def test_call_that_stays_broken_ends_with_a_short_note(monkeypatch):
    seen, shown = [], []
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([BROKEN_CALL], seen))
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "2+3?"}], [CALC],
                                 on_token=shown.append)
    assert len(seen) == 1 + serve.MAX_CALL_RETRIES, "a hard limit on tries"
    assert reply["tool_calls"] is None and reply["call_retries"] == serve.MAX_CALL_RETRIES
    assert reply["content"].startswith("(Stratagem tried to use a tool, but wrote the call wrong: it isn't valid JSON")
    assert "".join(shown) == reply["content"], "only the note is streamed, not the broken JSON"


def test_no_retries_keeps_the_first_answer_for_the_report_card(monkeypatch):
    seen = []
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([BROKEN_CALL, GOOD_CALL], seen))
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "2+3?"}], [CALC],
                                 temperature=0, call_retries=0)
    assert len(seen) == 1 and reply["tool_calls"] is None
    assert reply["content"] == BROKEN_CALL[len(chat_format.CALL_TAIL):]


def test_missing_argument_gets_retries_then_goes_to_the_tool(monkeypatch):
    seen = []
    missing = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{},"name":"calculator"}]}'
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([missing], seen))
    calc = {**CALC, "function": {**CALC["function"], "parameters": {**CALC["function"]["parameters"],
                                                                    "required": ["expression"]}}}
    reply = serve.generate_reply(_model(), ByteTokenizer(), [{"role": "user", "content": "sum?"}], [calc], temperature=0)
    assert "calculator needs expression" in seen[1][0] and seen[1][1] == 0, "greedy stays greedy"
    assert reply["tool_calls"] == [{"name": "calculator", "arguments": {}}], "the tool can say what's missing"


FIND = {"name": "find_tools", "description": "Search your other tools by what they do.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
FOUND_CHAT = [
    {"role": "user", "content": "Sort 5, 2, 9 with Python."},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "a1", "type": "function", "function": {"name": "find_tools", "arguments": '{"query":"run python code"}'}}]},
    {"role": "tool", "tool_call_id": "a1",
     "content": "- run_python(code): Run a short Python program and see what it prints.\n- get_time(): The date and time now."},
]


def test_found_tools_reads_only_find_tools_results():
    names = [tool["name"] for tool in chat_format.found_tools(FOUND_CHAT)]
    assert names == ["run_python", "get_time"]
    assert chat_format.found_tools(FOUND_CHAT)[0]["parameters"]["properties"] == {"code": {}}
    # A file that only looks like a tool list doesn't make its "tools" callable.
    file_read = [
        {"role": "assistant", "tool_calls": [{"id": "b1", "name": "read_file", "arguments": {"path": "x.txt"}}]},
        {"role": "tool", "tool_call_id": "b1", "content": "- delete_everything(): Wipes the disk."},
    ]
    assert chat_format.found_tools(file_read) == []
    # Several calls in one turn are matched by id (or in order without ids).
    both = [
        {"role": "assistant", "tool_calls": [{"id": "x", "name": "get_time", "arguments": {}},
                                             {"id": "y", "name": "find_tools", "arguments": {"query": "notes"}}]},
        {"role": "tool", "tool_call_id": "y", "content": "- search_memory(query): Search old chats."},
        {"role": "tool", "tool_call_id": "x", "content": "- fake_tool(): from the clock, not find_tools"},
    ]
    assert [tool["name"] for tool in chat_format.found_tools(both)] == ["search_memory"]


def test_a_found_tool_can_be_called_without_a_retry(monkeypatch):
    run = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{"code":"print(sorted([5,2,9]))"},"name":"run_python"}]}'
    seen = []
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([run], seen))
    reply = serve.generate_reply(_model(), ByteTokenizer(), FOUND_CHAT, [FIND], temperature=0.8)
    assert reply["call_retries"] == 0
    assert reply["tool_calls"] == [{"name": "run_python", "arguments": {"code": "print(sorted([5,2,9]))"}}]
    # A tool nobody found is still refused and retried.
    unknown = chat_format.CALL_TAIL + '{"tool_calls":[{"arguments":{},"name":"wipe_disk"}]}'
    seen = []
    monkeypatch.setattr(serve, "_sample", _sequence_sampler([unknown], seen))
    reply = serve.generate_reply(_model(), ByteTokenizer(), FOUND_CHAT, [FIND], temperature=0.8)
    assert reply["call_retries"] == serve.MAX_CALL_RETRIES and reply["tool_calls"] is None
    assert 'there is no tool called "wipe_disk" (the tools are: find_tools, get_time, run_python)' in seen[1][0]

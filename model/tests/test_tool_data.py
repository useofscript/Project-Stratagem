import json
import random
from pathlib import Path

from stratagem_model import chat_format, tool_data
from stratagem_model.dataset_prep import validate_record
from stratagem_model.sft import IGNORE_INDEX, encode_messages
from stratagem_model.tokenizer import ByteTokenizer


def test_practice_fits_validates_and_covers_every_kind():
    records = tool_data.generate(600, context=512, seed=1)
    assert len(records) == 600
    kinds = {r["metadata"]["source"].split(": ")[1] for r in records}
    assert kinds == {maker.__name__ for maker, _ in tool_data.MAKERS}
    for index, record in enumerate(records):
        validate_record(record, Path("practice"), index)
        assert tool_data.fits(record["messages"], 512)


def test_calls_only_use_listed_or_found_tools():
    for record in tool_data.generate(400, seed=2):
        system = next((m["content"] for m in record["messages"] if m["role"] == "system"), "")
        available = {line[2:].split("(")[0] for line in system.splitlines() if line.startswith("- ")}
        for message in record["messages"]:
            if message["role"] == "tool":
                available |= {line[2:].split("(")[0] for line in message["content"].splitlines() if line.startswith("- ")}
            for call in message.get("tool_calls", []):
                assert call["name"] in available, (call, available)


def test_answers_use_the_tool_result():
    rng = random.Random(3)
    for _ in range(50):
        messages, _ = tool_data.calculator(rng)
        assert messages[2]["content"] in messages[3]["content"]


def test_tool_list_is_trained_as_context_not_target():
    record = tool_data.generate(1, seed=4)[0]
    tokenizer = ByteTokenizer()
    ids, labels = encode_messages(record["messages"], tokenizer, 512)
    supervised = tokenizer.decode([t for t in labels if t != IGNORE_INDEX])
    assert chat_format.TOOLS_HEADER not in supervised


def test_builtin_tools_file_is_what_the_app_reads():
    tools = json.loads(chat_format.BUILTIN_TOOLS_FILE.read_text(encoding="utf-8"))
    assert [t["name"] for t in tools] == ["find_tools", "remember", "calculator", "get_time"]
    assert all(len(chat_format.tool_line(t)) < 80 for t in tools)

import random

from stratagem_model import chat_format, lookup_practice, math_data
from stratagem_model.sft import encode_messages
from stratagem_model.tokenizer import ByteTokenizer

# The same line the app writes (src/lookup.rs, test found_line_matches_training).
APP_LINE = "- your file Game/plan.txt (Dec 28): Level 3 needs a lava floor and two checkpoints."


def test_found_lines_match_the_app():
    line = lookup_practice.found_line("your file Game/plan.txt", "Dec 28",
                                      "Level 3 needs a lava floor and two checkpoints.")
    assert line == APP_LINE
    assert lookup_practice.found_block([line]).startswith(chat_format.LOOKUP_HEADER + "\n")


def test_all_three_cases_are_made_and_encode():
    records = lookup_practice.generate(300, context=1024, seed=1)
    assert len(records) == 300
    cases = {record["metadata"]["lookup_case"] for record in records}
    assert cases == {"answer", "missing", "general"}
    for record in records[:50]:
        encode_messages(record["messages"], ByteTokenizer(), 1024)
        assert chat_format.LOOKUP_HEADER in record["messages"][0]["content"]


def _found(record):
    system = record["messages"][0]["content"]
    return [line.split("): ", 1)[1] for line in system.splitlines() if line.startswith("- ")]


def test_answers_come_from_a_piece_found_and_say_where():
    for record in lookup_practice.generate(200, context=1024, seed=2):
        answer = record["messages"][-1]["content"]
        found = _found(record)
        case = record["metadata"]["lookup_case"]
        if case == "answer":
            assert any(word in answer for word in ("says", "According to", "That's from"))
            # The fact it answers from is one of the pieces found, and its last word is in the answer.
            source = record["metadata"]["answer_from"]
            assert source in found
            assert source.split(".")[0].split()[-1] in answer
        elif case == "missing":
            assert "find" in answer
            assert not any(piece.rstrip(".").lower() in answer.lower() for piece in found)


def test_same_seed_same_chats_and_held_out_maths_left_out():
    assert lookup_practice.generate(20, seed=9) == lookup_practice.generate(20, seed=9)
    records = lookup_practice.generate(100, seed=3, is_held_out=math_data.is_held_out)
    assert not any(math_data.is_held_out([m["content"] for m in r["messages"]]) for r in records)


def test_one_is_varied():
    rng = random.Random(0)
    questions = {lookup_practice.one(rng)["messages"][1]["content"] for _ in range(100)}
    assert len(questions) > 40

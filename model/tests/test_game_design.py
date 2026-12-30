import json
import re

import pytest

from stratagem_model import game_design
from stratagem_model.math_data import is_held_out
from stratagem_model.report_card import drop_leaks
from stratagem_model.sft import encode_messages
from stratagem_model.tokenizer import ByteTokenizer


@pytest.fixture(scope="module")
def records():
    return game_design.generate(400, context=4096, seed=11, is_held_out=is_held_out)


def test_generates_the_asked_count_and_is_repeatable(records):
    assert len(records) == 400
    assert game_design.generate(30, context=4096, seed=11, is_held_out=is_held_out) == records[:30]
    kinds = {record["metadata"]["source"].split(": ")[1] for record in records}
    assert kinds == {maker.__name__ for maker, _ in game_design.MAKERS}


def test_every_chat_fits_and_is_marked_as_our_own(records):
    for record in records:
        assert len(json.dumps(record["messages"]).encode()) < 4096 * 2
        assert record["metadata"]["license"] == game_design.LICENSE
        assert record["metadata"]["domain"] == "games"
        assert record["messages"][-1]["role"] == "assistant"
        encode_messages(record["messages"], ByteTokenizer(), 8192)  # the shared chat format accepts them


def test_every_game_kind_shows_up_and_plans_have_all_five_parts(records):
    import random

    for make in game_design.GAMES:
        game = make(random.Random(5))
        plan = game.plan()
        for heading in ("**Idea:**", "**Rules:**", "**Parts** (all in a Model called", "**Scripts:**", "**Test plan:**"):
            assert heading in plan, (make.__name__, heading)
        assert game.kind in game_design.KIND_WORDS
        assert game.steps and game.tests and game.scripts
        # Every plan with its code fits the word-piece model's window (about 4096 letters).
        assert len(plan.encode()) < 3000, make.__name__
    plans = [r for r in records if "plan_chat" in r["metadata"]["source"]]
    titles = {r["messages"][-1]["content"].split(".")[0] for r in plans}
    assert len(titles) > 20


def test_too_big_asks_get_an_honest_small_first_step(records):
    big = [r for r in records if "too_big_chat" in r["metadata"]["source"]]
    assert big
    for record in big:
        answer = record["messages"][-1]["content"]
        assert "too big to build in one go" in answer
        assert answer.rstrip().endswith("?")


def test_no_report_card_leaks_and_no_other_platform_names(records):
    kept, dropped = drop_leaks(list(records))
    assert dropped == 0 and len(kept) == len(records)
    text = json.dumps(records)
    assert "Roblox" not in text and "Marketplace" not in text


# Guts & Bolts' script help lists these (src/scripting/ScriptHelp.cpp in guts-bolts/guts-bolts).
ALLOWED_NAMES = {
    "script", "game", "workspace", "Instance", "Vector3", "Color3", "Enum", "Gui", "Sounds", "math", "ipairs",
    "wait", "time", "pairs",
}
KEYWORDS = {"local", "function", "end", "if", "then", "else", "elseif", "for", "do", "while", "return", "not",
            "and", "or", "nil", "true", "false", "in", "break", "repeat", "until"}


def _code(source):
    # Drop comments and strings so only code words are left.
    source = re.sub(r"--[^\n]*", "", source)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', source)


def _block_balance(source):
    """Lua blocks open with function / if / for / while and close with end."""
    code = _code(source)
    words = re.findall(r"[A-Za-z_]+", code)
    opens = sum(1 for w in words if w in {"function", "if", "while"})
    # 'for ... do' and 'while ... do' share 'do': count for-loops by 'for', while by 'while'.
    opens += sum(1 for w in words if w == "for")
    return opens - words.count("end")


@pytest.mark.parametrize("name", sorted(game_design.SCRIPTS))
def test_every_script_template_is_balanced_and_uses_known_names(name):
    source = game_design.SCRIPTS[name]
    assert _block_balance(source) == 0, name
    locals_ = set(re.findall(r"local\s+(?:function\s+)?([A-Za-z_]+)", _code(source)))
    locals_ |= set(re.findall(r"for\s+([A-Za-z_]+)", _code(source)))
    locals_ |= set(re.findall(r"for\s+[A-Za-z_]+,\s*([A-Za-z_]+)", _code(source)))
    locals_ |= set(re.findall(r"function\(([A-Za-z_]+)", _code(source)))
    # Names at the start of an expression (not after a '.' or ':') must be known.
    for word in re.findall(r"(?<![.:\w])([A-Za-z_]\w*)", _code(source)):
        assert word in KEYWORDS | ALLOWED_NAMES | locals_ or word[0].isdigit(), (name, word)

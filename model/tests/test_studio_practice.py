import json
import re
from pathlib import Path

import pytest

from stratagem_model import game_design, studio_practice
from stratagem_model.math_data import is_held_out
from stratagem_model.report_card import drop_leaks
from stratagem_model.sft import IGNORE_INDEX, encode_messages
from stratagem_model.tokenizer import ByteTokenizer
from stratagem_model.tool_skills import tool_steps_per_question

REPO = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "fixtures" / "gnb_studio_golden.json"
RUST = (REPO / "src" / "gnb_studio.rs").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def records():
    return studio_practice.generate(500, context=4096, seed=3, is_held_out=is_held_out)


def test_answers_match_the_apps_golden_file():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert len(golden["cases"]) >= 15
    for case in golden["cases"]:
        assert studio_practice.answer(case["tool"], case["structured"]) == case["answer"], case["name"]
    for case in golden["test_game"]:
        assert studio_practice.test_answer(case["seconds"], case["errors"]) == case["answer"]


def _rust_list(name):
    block = RUST.split(f"pub const {name}: &[&str] = &[", 1)[1].split("];", 1)[0]
    return re.findall(r'"([a-z_]+)"', block)


def test_the_app_and_the_practice_agree_on_studio_settings():
    rust_keywords = dict(re.findall(r"\(\s*\"([a-z_]+)\",\s*\"([^\"]+)\",?\s*\)", RUST.split("pub const KEYWORDS", 1)[1].split("];", 1)[0]))
    assert rust_keywords == studio_practice.STUDIO_KEYWORDS
    assert tuple(_rust_list("NEVER_BY_DEFAULT")) == studio_practice.NEVER_BY_DEFAULT
    assert f'description: "{studio_practice.TEST_TOOL["description"]}"' in RUST.replace(".to_owned()", "")
    assert f'keywords: "{studio_practice.TEST_KEYWORDS}"' in RUST.replace(".to_owned()", "")
    assert f"MAX_ANSWER_CHARS: usize = {studio_practice.MAX_ANSWER_CHARS};" in RUST
    assert f"DEFAULT_SECONDS: u64 = {studio_practice.DEFAULT_SECONDS};" in RUST
    # Every look-only tool the app allows is one Studio marks read-only.
    read_only = {tool["name"] for tool in studio_practice.STUDIO["tools"] if tool["read_only"]}
    assert set(_rust_list("LOOK_ONLY")) <= read_only
    names = {tool["name"] for tool in studio_practice.STUDIO["tools"]}
    assert {"build", "create_script", "edit_script", "read_script", "playtest", "get_errors", "save_game"} <= names


def test_generates_the_asked_count_and_is_repeatable(records):
    assert len(records) == 500
    assert studio_practice.generate(30, context=4096, seed=3, is_held_out=is_held_out) == records[:30]
    kinds = {record["metadata"]["source"].split(": ")[1] for record in records}
    assert kinds == {maker.__name__ for maker, _ in studio_practice.MAKERS}


def test_every_chat_fits_and_keeps_to_four_tool_steps(records):
    for record in records:
        ids, labels = encode_messages(record["messages"], ByteTokenizer(), 9000)
        assert len(ids) <= 4096 + 1
        assert any(label != IGNORE_INDEX for label in labels)
        assert max(tool_steps_per_question(record["messages"]), default=0) <= studio_practice.MAX_TOOL_STEPS
        assert record["messages"][-1]["role"] == "assistant" and "content" in record["messages"][-1]


def test_publishing_is_never_offered_or_called(records):
    for record in records:
        for message in record["messages"]:
            if message["role"] == "tool":
                assert "publish_game(" not in message["content"] and "manage_game(" not in message["content"]
            for call in message.get("tool_calls", []):
                assert call["name"] not in studio_practice.NEVER_BY_DEFAULT


def test_tool_calls_use_real_tools_and_real_arguments(records):
    known = dict(studio_practice.STUDIO_TOOLS)
    known["test_game"] = studio_practice.TEST_TOOL
    for record in records:
        for message in record["messages"]:
            for call in message.get("tool_calls", []):
                if call["name"] == "find_tools":
                    continue
                tool = known[call["name"]]
                assert set(call["arguments"]) <= set(tool["parameters"]["properties"]), call


def test_builds_are_the_games_from_the_planning_practice(records):
    builds = [call for r in records for m in r["messages"] for call in m.get("tool_calls", []) if call["name"] == "build"]
    assert builds
    models = {build["arguments"]["model"] for build in builds}
    assert len(models) > 10
    for build in builds:
        for part in build["arguments"]["parts"]:
            assert part.get("shape", "Block") in ("Block", "Ball", "Cylinder")
            assert len(part["position"]) == 3 and len(part["size"]) == 3


def test_deliberate_mistakes_are_never_trained_on(records):
    tokenizer = ByteTokenizer()
    for record in records:
        untrained = [m for m in record["messages"] if m.get("train") is False]
        if not untrained:
            continue
        ids, labels = encode_messages(record["messages"], tokenizer, 9000)
        taught = tokenizer.decode([label for label in labels if label != IGNORE_INDEX])
        for message in untrained:
            source = message["tool_calls"][0]["arguments"]["source"]
            assert json.dumps(source)[1:-1] not in taught


def test_fixes_explain_ask_then_test_again(records):
    fixes = [r for r in records if r["metadata"]["source"].endswith(": fix_chat")]
    assert fixes
    for record in fixes:
        messages = record["messages"]
        asks = [m for m in messages if m["role"] == "assistant" and "content" in m and m["content"].endswith("Should I fix it?")]
        assert len(asks) == 1
        calls = [c["name"] for m in messages for c in m.get("tool_calls", [])]
        assert calls[-3:] == ["read_script", "edit_script", "test_game"]
        assert "No errors." in [m for m in messages if m["role"] == "tool"][-1]["content"]


def test_every_mistake_matches_a_real_studio_error_shape():
    import random

    patterns = (r":\d+: attempt to index a nil value \(local '\w+'\)$", r":\d+: attempt to call a nil value \(field 'Lable'\)$",
                r":\d+: 'Colour' can't be set on Part \"Part\"$")
    seen = 0
    for seed in range(40):
        game = random.Random(seed).choice(game_design.GAMES)(random.Random(seed))
        for script in game.scripts:
            for mistake in studio_practice.MISTAKES:
                found = mistake(script, game)
                if found is None:
                    continue
                broken, error, why, old, new, fixed = found
                assert any(re.search(p, error) for p in patterns), error
                assert old in broken and broken.replace(old, new, 1) == script.source
                seen += 1
    assert seen > 20


def test_no_report_card_leaks_and_no_other_platform_names(records):
    kept, dropped = drop_leaks(list(records))
    assert dropped == 0
    # What Stratagem says (Studio's own tool list can name other formats it exports to).
    said = [m.get("content", "") + json.dumps(m.get("tool_calls", [])) for r in records for m in r["messages"]
            if m["role"] in ("assistant", "user")]
    assert not [t for t in said if "Roblox" in t or "Marketplace" in t]

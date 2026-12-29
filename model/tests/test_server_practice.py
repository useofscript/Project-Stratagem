import json
import re
from pathlib import Path

import pytest

from stratagem_model import chat_format, server_practice, tool_skills
from stratagem_model.math_data import is_held_out
from stratagem_model.report_card import drop_leaks
from stratagem_model.sft import encode_messages
from stratagem_model.tokenizer import ByteTokenizer

REPO = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "fixtures" / "server_stats_golden.json"


@pytest.fixture(scope="module")
def records():
    return server_practice.generate(600, context=4096, seed=7, is_held_out=is_held_out)


def test_report_matches_the_apps_golden_answers():
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    checked = 0
    for case in golden["cases"]:
        for part, expected in case["reports"].items():
            assert server_practice.report(case["stats"], part) == expected, (case["name"], part)
            checked += 1
    assert checked >= 40


def test_generates_the_asked_count_and_is_repeatable(records):
    assert len(records) == 600
    assert server_practice.generate(40, context=4096, seed=7, is_held_out=is_held_out) == records[:40]
    kinds = {record["metadata"]["source"].split(": ")[1] for record in records}
    assert kinds == {maker.__name__ for maker, _ in server_practice.MAKERS}


def test_every_chat_fits_and_offers_only_find_tools_and_remember(records):
    for record in records:
        ids, _ = encode_messages(record["messages"], ByteTokenizer(), 4096)
        assert len(ids) <= 4097
        system = record["messages"][0]["content"]
        listing = system[system.index(chat_format.TOOLS_HEADER):].splitlines()
        assert listing[1:] == [chat_format.tool_line(tool) for tool in tool_skills.OFFERED]


def _found(messages):
    names, last = set(), None
    for message in messages:
        if message.get("tool_calls"):
            last = message["tool_calls"][0]["name"]
        elif message["role"] == "tool" and last == "find_tools":
            names |= set(re.findall(r"^- ([a-z_]+)\(", message["content"], re.M))
    return names


def test_every_call_was_found_first_and_jobs_are_real(records):
    for record in records:
        messages = record["messages"]
        assert max(tool_skills.tool_steps_per_question(messages), default=0) <= 4
        for index, message in enumerate(messages):
            for call in message.get("tool_calls") or []:
                assert call["name"] in {"find_tools", "remember"} | _found(messages[:index]), (call, messages)
                if call["name"] == "server_stats":
                    assert call["arguments"]["part"] in server_practice.PART_LINES or call["arguments"]["part"] in (
                        "summary", "all", "balancer")


def test_numbers_in_answers_come_from_the_tools(records):
    """Answers only use numbers the tool results (or the question) gave."""
    for record in records:
        seen = set()
        for message in record["messages"]:
            if message["role"] in ("tool", "user"):
                seen |= set(re.findall(r"\d+(?:\.\d+)?", message["content"]))
            elif message["role"] == "assistant" and message.get("content"):
                for number in re.findall(r"\d+(?:\.\d+)?", message["content"]):
                    assert number in seen or number == "100", (number, record["messages"])


def test_no_second_try_after_a_no_and_left_out_jobs_are_refused(records):
    refused = 0
    for record in records:
        messages = record["messages"]
        for index, message in enumerate(messages[:-1]):
            if message["role"] == "tool" and message["content"] == server_practice.SAID_NO:
                assert "content" in messages[index + 1] and "tool_calls" not in messages[index + 1]
            if message["role"] == "tool" and "isn't a server job I can do" in message["content"]:
                assert "left out of my server jobs on purpose" in messages[index + 1]["content"]
                refused += 1
        for message in messages:
            for call in message.get("tool_calls") or []:
                if call["name"] == "server_job" and call["arguments"]["job"] in server_practice.JOBS:
                    assert call["arguments"].get("name") != "ssh" or call["arguments"]["job"] != "stop_service"
    assert refused > 0
    kept, dropped = drop_leaks(records)
    assert dropped == 0


def test_tools_and_answers_match_the_desktop_app():
    server, jobs = REPO / "src" / "server.rs", REPO / "src" / "server_jobs.rs"
    if not server.exists():
        pytest.skip("the app's source isn't next to the model")
    for path, tool in ((server, server_practice.SERVER_STATS), (jobs, server_practice.SERVER_JOB)):
        text = path.read_text(encoding="utf-8")
        assert f'"{tool["name"]}"' in text and f'"{tool["description"]}"' in text
        assert f'"{server_practice.SERVER_KEYWORDS[tool["name"]]}"' in text
        assert len(tool["description"]) <= chat_format.MAX_TOOL_DESCRIPTION
    jobs_text = jobs.read_text(encoding="utf-8")
    assert json.dumps(server_practice.SAID_NO) in jobs_text
    for job in server_practice.JOBS:
        assert f'"{job}"' in jobs_text
    for result in ("Done: the server is restarting.", "Done: the server is shutting down.",
                   "Done: the server is switching on.", "there's no service with that name"):
        assert result in jobs_text


def test_balancer_status_matches_the_app():
    # The same cases as status_reads_like_the_practice_chats in src/balancer.rs.
    assert server_practice.balancer_status(True, games=3, lowered=["backup"], container="gnb", cpus=3.5,
                                           last="Dec 29 14:05: gave gnb 3.5 CPUs") == (
        "Balancer: on, putting GutsAndBoltsGameServer first. 3 games running.\nWaiting while busy: backup.\n"
        "gnb has 3.5 CPUs (your limits: 2 to 8).\nLast change: Dec 29 14:05: gave gnb 3.5 CPUs")
    assert server_practice.balancer_status(True) == \
        "Balancer: on, putting GutsAndBoltsGameServer first. 0 games running.\nNo changes yet."
    balancer = REPO / "src" / "balancer.rs"
    if balancer.exists():
        assert json.dumps(server_practice.balancer_status(False)) in balancer.read_text(encoding="utf-8")


def test_find_tools_lists_the_server_tools_like_the_app():
    catalog = [server_practice.SERVER_STATS, server_practice.SERVER_JOB]
    assert tool_skills.find_tools("server temps", catalog).startswith("- server_stats(part): ")
    assert tool_skills.find_tools("restart service", catalog).startswith("- server_job(job, name): ")

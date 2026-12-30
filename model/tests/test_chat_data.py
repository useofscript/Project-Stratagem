import gzip
import json

import pytest

from stratagem_model import chat_data
from stratagem_model.sft import SFTDataset
from stratagem_model.tokenizer import ByteTokenizer


def node(role, text, rank=0, lang="en", replies=(), **extra):
    return {"role": role, "text": text, "rank": rank, "lang": lang, "replies": list(replies), **extra}


def tree(tree_id, prompt):
    return {"message_tree_id": tree_id, "prompt": prompt}


def sample_trees():
    best = node("assistant", "Water boils at 100 degrees Celsius at sea level. It boils at a lower temperature on mountains.",
                replies=[node("prompter", "Why lower?", replies=[
                    node("assistant", "Air pressure is lower up high, so water needs less heat to boil.")])])
    second = node("assistant", "At sea level, 100 C. That is 212 F, and less up a mountain because air is thinner.", rank=1)
    synthetic = node("assistant", "Synthetic answer that should never be used at all by anyone.", rank=2, synthetic=True)
    return [
        tree("t1", node("prompter", "At what temperature does water boil?", rank=None, replies=[best, second, synthetic])),
        tree("t2", node("prompter", "Bonjour?", lang="fr", rank=None, replies=[node("assistant", "Bonjour !", lang="fr")])),
        tree("t3", node("prompter", "Who are you?", rank=None,
                        replies=[node("assistant", "I am Open Assistant, a chat model made by LAION volunteers.")])),
    ]


def test_trim_answer_cuts_at_sentence_end():
    text = "First sentence is here. " * 20
    cut = chat_data.trim_answer(text, 130, minimum=50)
    assert cut is not None and cut.endswith(".") and len(cut.encode()) <= 130
    assert chat_data.trim_answer("short", 100) == "short"
    assert chat_data.trim_answer("no sentence end anywhere in this long text " * 10, 100, minimum=10) is None


def test_trim_answer_never_ends_inside_code_block():
    text = "Here is code.\n```lua\nlocal x = 1\nprint(x)\n" + "x = x + 1\n" * 50 + "```"
    assert chat_data.trim_answer(text, 60, minimum=5) == "Here is code."
    assert chat_data.trim_answer(text, 60, minimum=20) is None


def test_build_records_keeps_human_english_and_drops_other_identities():
    records, counts = chat_data.build_records(sample_trees(), context=512)
    texts = [m["content"] for r in records for m in r["messages"]]
    assert counts["english_trees"] == 2
    assert not any("Synthetic" in t or "Bonjour" in t or "Open Assistant" in t for t in texts)
    assert len(records) == 2  # best path (two exchanges) + second-best answer
    longest = max(records, key=lambda r: len(r["messages"]))
    assert [m["role"] for m in longest["messages"] if m["role"] != "system"] == ["user", "assistant"] * 2
    for record in records:
        assert record["metadata"]["license"] == "Apache-2.0"
        assert chat_data.conversation_cost(record["messages"]) <= 513


def labels(**scores):
    return {"labels": {"name": list(scores), "value": list(scores.values()), "count": [3] * len(scores)}}


def test_low_rated_messages_are_left_out():
    assert chat_data.low_rated(node("assistant", "x", **labels(spam=0.67)))
    assert chat_data.low_rated(node("assistant", "x", **labels(quality=0.1, spam=0.0)))
    assert chat_data.low_rated(node("assistant", "x", labels={"fails_task": 0.5}))
    assert not chat_data.low_rated(node("assistant", "x", **labels(spam=0.33, quality=0.75, humor=0.9)))
    assert not chat_data.low_rated(node("assistant", "x")), "messages without labels are kept"

    good = "Paris is the capital of France. It has been the capital for a very long time."
    spammy = "Buy cheap watches at my shop today, the best deals anywhere on the internet for you."
    trees = [
        tree("q1", node("prompter", "What is the capital of France?", rank=None, replies=[
            node("assistant", spammy, rank=0, **labels(spam=1.0)),
            node("assistant", good, rank=1, **labels(quality=0.8)),
        ])),
        tree("q2", node("prompter", "Tell me my neighbour's phone number.", rank=None, **labels(pii=0.75),
                        replies=[node("assistant", good)])),
    ]
    records, counts = chat_data.build_records(trees, context=512)
    answers = [m["content"] for r in records for m in r["messages"] if m["role"] == "assistant"]
    assert answers == [good], "the spam answer is dropped and the next-best answer takes its place"
    assert counts["low_rated_messages"] == 2


def test_fit_conversation_respects_small_context():
    turns = [{"role": "user", "content": "Tell me about rivers."},
             {"role": "assistant", "content": "Rivers carry water to the sea. " * 30}]
    fitted = chat_data.fit_conversation(turns, 200)
    assert fitted is not None and chat_data.conversation_cost(fitted) <= 201
    assert fitted[-1]["content"].endswith(".")
    assert chat_data.fit_conversation(turns, 40) is None


def test_prepare_chat_data_splits_and_trains(tmp_path):
    trees = [tree(f"t{i}", node("prompter", f"Question number {i}?", rank=None,
                                replies=[node("assistant", f"This is the answer to question {i}. It is short.")]))
             for i in range(40)]
    trees_path = tmp_path / "trees.jsonl.gz"
    with gzip.open(trees_path, "wt", encoding="utf-8") as stream:
        for item in trees:
            stream.write(json.dumps(item) + "\n")
    summary = chat_data.prepare_chat_data(tmp_path / "out", trees_path, {"name": "test", "license": "Apache-2.0"},
                                          context=512)
    assert summary["tool_practice"] <= 10  # a quarter as many as the 40 human-written ones
    assert summary["maths_worked"] + summary["maths_calculator"] == 6  # 15% as many
    assert summary["maths_gsm8k"] == 0  # no GSM8K file given
    assert summary["tool_skills_practice"] <= 6  # 15% as many; most need a longer window than 512
    assert summary["server_practice"] <= 2  # 4% as many; most need a longer window than 512
    assert summary["game_planning_practice"] <= 2  # 5% as many; most need a longer window than 512
    assert summary["lookup_practice"] == 2  # 5% as many
    assert summary["studio_practice"] <= 2  # 5% as many; none fit 512
    assert (summary["train_records"] + summary["validation_records"]
            == 40 + summary["tool_practice"] + summary["tool_skills_practice"] + summary["server_practice"]
            + summary["game_planning_practice"] + summary["lookup_practice"] + summary["studio_practice"] + 6)
    assert summary["format"] == chat_data.DATA_FORMAT
    sources = json.loads((tmp_path / "out" / "SOURCES.json").read_text())
    assert sources["sources"][0]["license"] == "Apache-2.0"
    assert "generated by code" in sources["sources"][1]["name"]
    assert "math_data.py" in sources["sources"][2]["name"]
    assert "tool_skills.py" in sources["sources"][3]["name"]
    assert "server_practice.py" in sources["sources"][4]["name"]
    dataset = SFTDataset(tmp_path / "out" / "train.jsonl", context_length=512, tokenizer=ByteTokenizer())
    assert len(dataset) == summary["train_records"]  # every conversation fits one window
    assert (tmp_path / "out" / "COMPLETE.json").exists()


def test_find_trees_file_checks_licence():
    info = {"cardData": {"license": "apache-2.0"},
            "siblings": [{"rfilename": "2023-11-05_oasst2_all.trees.jsonl.gz"},
                         {"rfilename": "2023-11-05_oasst2_ready.trees.jsonl.gz"}]}
    assert chat_data.find_trees_file(info) == "2023-11-05_oasst2_ready.trees.jsonl.gz"
    with pytest.raises(chat_data.ChatDataError):
        chat_data.find_trees_file({**info, "cardData": {"license": "cc-by-nc-4.0"}})
    with pytest.raises(chat_data.ChatDataError):
        chat_data.find_trees_file({"cardData": {"license": "apache-2.0"}, "siblings": []})


def test_fetch_oasst_downloads_once(tmp_path):
    payload = gzip.compress(b'{"prompt": {}}\n')
    info = {"cardData": {"license": "apache-2.0"}, "sha": "abc",
            "siblings": [{"rfilename": "x_ready.trees.jsonl.gz"}]}
    calls = []

    def getter(url, timeout=60.0):
        calls.append(url)
        return json.dumps(info).encode() if url == chat_data.OASST_API else payload

    path, source = chat_data.fetch_oasst(tmp_path, getter=getter)
    chat_data.fetch_oasst(tmp_path, getter=getter)
    assert path.read_bytes() == payload
    assert source["license"] == "Apache-2.0" and source["revision"] == "abc"
    assert sum(1 for url in calls if url != chat_data.OASST_API) == 1


def test_prepare_chat_data_adds_gsm8k(tmp_path):
    trees = [tree(f"t{i}", node("prompter", f"Question number {i}?", rank=None,
                                replies=[node("assistant", f"This is the answer to question {i}. It is short.")]))
             for i in range(40)]
    trees_path = tmp_path / "trees.jsonl.gz"
    with gzip.open(trees_path, "wt", encoding="utf-8") as stream:
        for item in trees:
            stream.write(json.dumps(item) + "\n")
    gsm8k = tmp_path / "gsm8k.jsonl"
    gsm8k.write_text("".join(json.dumps({"question": f"Ana has {n} pens and buys 2 more. How many now?",
                                         "answer": f"{n} + 2 = <<{n}+2={n + 2}>>{n + 2}\n#### {n + 2}"}) + "\n"
                             for n in range(10, 20)), encoding="utf-8")
    summary = chat_data.prepare_chat_data(tmp_path / "out", trees_path, {"name": "test", "license": "Apache-2.0"},
                                          context=512, gsm8k_path=gsm8k)
    assert summary["maths_gsm8k"] == 4  # 10% as many as the human-written chats
    sources = json.loads((tmp_path / "out" / "SOURCES.json").read_text())
    assert sources["sources"][-1]["license"] == "MIT"

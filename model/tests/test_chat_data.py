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
                                          context=256)
    assert summary["train_records"] + summary["validation_records"] == 40
    assert summary["validation_records"] == 2
    sources = json.loads((tmp_path / "out" / "SOURCES.json").read_text())
    assert sources["sources"][0]["license"] == "Apache-2.0"
    dataset = SFTDataset(tmp_path / "out" / "train.jsonl", context_length=256, tokenizer=ByteTokenizer())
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

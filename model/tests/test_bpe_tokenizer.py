from stratagem_model.bpe_tokenizer import ByteBPETokenizer


def test_bpe_round_trip_unicode_and_special_tokens():
    tokenizer = ByteBPETokenizer.train("hello hello café 🤖\n" * 8, num_merges=40)
    text = "Stratagem — café 🤖\nhello hello"
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids) == text


def test_bpe_learns_merges_and_reduces_repeated_text():
    tokenizer = ByteBPETokenizer.train("hello world " * 100, num_merges=30)
    assert len(tokenizer.merges) > 0
    text = "hello world " * 10
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8"))


def test_bpe_save_load_preserves_encoding(tmp_path):
    tokenizer = ByteBPETokenizer.train("abcabc abcabc xyzxyz " * 10, num_merges=25)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = ByteBPETokenizer.load(path)
    assert loaded.encode("abcabc xyzxyz") == tokenizer.encode("abcabc xyzxyz")
    assert loaded.decode(loaded.encode("café 🤖")) == "café 🤖"


def test_bpe_rejects_invalid_merge_references():
    import pytest

    with pytest.raises(ValueError, match="not been created"):
        ByteBPETokenizer([bytes([value]) for value in range(256)] + [b"ab"], [(259, 3)])


def test_bpe_sft_jsonl_reader_uses_message_content_not_metadata(tmp_path):
    import json

    from stratagem_model.tokenizer_train import read_sft_jsonl

    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "Write Python."},
            {"role": "assistant", "content": "print('hello')"},
        ],
        "metadata": {"source": "private-source-name", "license": "test-license"},
    }) + "\\n", encoding="utf-8")
    corpus = read_sft_jsonl([str(path)])
    assert "Write Python." in corpus
    assert "print('hello')" in corpus
    assert "private-source-name" not in corpus

import json
import subprocess
import sys

import pytest

from stratagem_model.chat_format import ASSISTANT_OPEN, CALL_TAIL, TEXT_TAIL
from stratagem_model.stratagem_bpe import BOS_ID, EOS_ID, StratagemBPE
from stratagem_model.tokenizer_loader import load_tokenizer

TEXT = (
    "Once upon a time there was a robot named Stratagem. It read books and wrote code.\n"
    "local function greet(name)\n    return \"Hello, \" .. name\nend\n"
    "The answer is 12 times 7, which is 84. Café, naïve, 🤖!\n"
) * 30


def trained(vocab=400):
    return StratagemBPE.train(TEXT, vocab)


def test_round_trip_is_lossless_including_unicode_and_odd_whitespace():
    tokenizer = trained()
    for text in (TEXT, "  \t\n\n  x", "日本語のテキスト", "a\r\nb", "", "émoji 🤖🤖 and 1234567890"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_learns_word_pieces_and_compresses():
    tokenizer = trained()
    assert 300 < tokenizer.vocab_size <= 400  # stops once every repeated piece is one token
    ids = tokenizer.encode(TEXT)
    assert len(TEXT.encode("utf-8")) / len(ids) > 2.5
    assert tokenizer.decode(tokenizer.encode(" robot")) == " robot"
    assert len(tokenizer.encode(" robot")) == 1


def test_digits_are_single_tokens_so_numbers_are_spelled_out():
    tokenizer = trained()
    pieces = [tokenizer.decode([i]) for i in tokenizer.encode("12 times 7 is 84")]
    assert pieces[:2] == ["1", "2"]
    assert " 8" in pieces and "4" in pieces


def test_special_tokens_and_bos_eos():
    tokenizer = trained()
    ids = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert tokenizer.decode(ids) == "hello"
    assert tokenizer.decode(ids, skip_special_tokens=False).startswith("<bos>")


def test_chat_markers_encode_the_same_split_or_joined():
    # Training gives "\n<assistant" and learns what follows; the server sends
    # the joined text. Both must give the same ids.
    tokenizer = StratagemBPE.train(TEXT + ("\n<assistant>\nHi\n<assistant_tool_call>\n{}\n<user>\nq" * 50), 500)
    for tail in (TEXT_TAIL, CALL_TAIL):
        assert tokenizer.encode(ASSISTANT_OPEN + tail) == tokenizer.encode(ASSISTANT_OPEN) + tokenizer.encode(tail)


def test_training_is_deterministic_and_save_load_round_trips(tmp_path):
    first, second = trained(), trained()
    assert first.merges == second.merges and first.fingerprint() == second.fingerprint()
    path = tmp_path / "tok.json"
    first.save(path)
    loaded = load_tokenizer(path)
    assert isinstance(loaded, StratagemBPE)
    assert loaded.encode(TEXT) == first.encode(TEXT)
    assert loaded.token_bytes == first.token_bytes
    assert json.loads(path.read_text())["type"] == "stratagem-bpe-v2"


def test_load_rejects_bad_merges(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"type": "stratagem-bpe-v2", "special_tokens": {"pad": 0, "bos": 1, "eos": 2},
                                "merges": [[9999, 3]]}))
    with pytest.raises(ValueError):
        StratagemBPE.load(path)


def test_stops_early_when_nothing_repeats():
    tokenizer = StratagemBPE.train("abc", 1000)
    assert tokenizer.vocab_size < 1000
    assert tokenizer.decode(tokenizer.encode("abcabc")) == "abcabc"


def test_cli_trains_from_a_sample_of_a_file(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT * 40, encoding="utf-8")
    out = tmp_path / "tok.json"
    subprocess.run([sys.executable, "-m", "stratagem_model.tokenizer_train", "--input", str(corpus), "--out", str(out),
                    "--vocab-size", "450", "--sample-mb", "0.05"], check=True, capture_output=True)
    tokenizer = load_tokenizer(out)
    assert 300 < tokenizer.vocab_size <= 450
    assert tokenizer.decode(tokenizer.encode(TEXT)) == TEXT

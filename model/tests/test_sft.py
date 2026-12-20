import json

import pytest

from stratagem_model.sft import IGNORE_INDEX, SFTDataset, encode_messages
from stratagem_model.tokenizer import ByteTokenizer


def test_sft_masks_user_and_system_tokens_but_trains_assistant():
    tokenizer = ByteTokenizer()
    ids, labels = encode_messages(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ],
        tokenizer,
        context_length=128,
    )
    supervised = [token for token in labels if token != IGNORE_INDEX]
    assert supervised
    assert tokenizer.decode(supervised) == "4"
    assert len(ids) == len(labels)


def test_sft_dataset_builds_shifted_fixed_context_examples(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "Explain Rust."},
            {"role": "assistant", "content": "Rust is a systems language."},
        ]}) + "\n",
        encoding="utf-8",
    )
    dataset = SFTDataset(path, context_length=64)
    inputs, targets = dataset[0]
    assert inputs.shape == targets.shape == (64,)
    assert (targets != IGNORE_INDEX).any()
    assert (targets == IGNORE_INDEX).any()


def test_sft_rejects_conversations_without_assistant_targets():
    with pytest.raises(ValueError, match="assistant message"):
        encode_messages([{"role": "user", "content": "Hello"}], ByteTokenizer(), 64)


def test_sft_dataset_uses_checkpoint_bpe_tokenizer(tmp_path):
    import json

    from stratagem_model.bpe_tokenizer import ByteBPETokenizer

    tokenizer = ByteBPETokenizer.train("hello world " * 20, num_merges=20)
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hello world"},
        ]}) + "\\n",
        encoding="utf-8",
    )
    dataset = SFTDataset(path, context_length=32, tokenizer=tokenizer)
    inputs, targets = dataset[0]
    assert inputs.shape == targets.shape == (32,)
    assert (targets != IGNORE_INDEX).any()

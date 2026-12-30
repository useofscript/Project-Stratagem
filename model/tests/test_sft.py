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
    # ">\n" after "\n<assistant" is trained too: it is how the model chooses
    # to answer rather than call a tool (see chat_format).
    assert tokenizer.decode(supervised) == ">\n4"
    assert tokenizer.decode(ids[1:]).endswith("\n<assistant>\n4")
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
        ]}) + "\n",
        encoding="utf-8",
    )
    dataset = SFTDataset(path, context_length=32, tokenizer=tokenizer)
    inputs, targets = dataset[0]
    assert inputs.shape == targets.shape == (32,)
    assert (targets != IGNORE_INDEX).any()


def test_sft_supervises_structured_assistant_tool_calls_but_masks_tool_results():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "user", "content": "Find the weather in Tokyo."},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "name": "mcp__weather__get_forecast",
                "arguments": {"location": "Tokyo"},
            }],
        },
        {"role": "tool", "content": '{"temperature": 12}'},
        {"role": "assistant", "content": "The forecast is 12 degrees."},
    ]
    _, labels = encode_messages(messages, tokenizer, context_length=256)
    supervised = tokenizer.decode([token for token in labels if token != IGNORE_INDEX])
    assert '_tool_call>\n{"tool_calls":' in supervised
    assert "call_1" not in supervised  # ids are left out to save context
    assert "mcp__weather__get_forecast" in supervised
    assert '"location":"Tokyo"' in supervised
    assert "The forecast is 12 degrees." in supervised
    assert '{"temperature": 12}' not in supervised


def test_sft_rejects_malformed_tool_call_arguments():
    with pytest.raises(ValueError, match="arguments must be an object"):
        encode_messages(
            [{"role": "assistant", "tool_calls": [{"id": "c1", "name": "mcp__x__y", "arguments": "bad"}]}],
            ByteTokenizer(),
            128,
        )


def test_sft_skips_assistant_messages_marked_train_false():
    tokenizer = ByteTokenizer()
    ids, labels = encode_messages(
        [
            {"role": "user", "content": "Add it."},
            {"role": "assistant", "content": "WRONG", "train": False},
            {"role": "user", "content": "Try again."},
            {"role": "assistant", "content": "right"},
        ],
        tokenizer,
        context_length=256,
    )
    supervised = tokenizer.decode([token for token in labels if token != IGNORE_INDEX])
    assert "WRONG" not in supervised and supervised == ">\nright"
    assert "WRONG" in tokenizer.decode(ids[1:])  # still there as context
    with pytest.raises(ValueError):
        encode_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x", "train": False}],
                        tokenizer, context_length=64)

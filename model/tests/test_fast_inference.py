import pytest
import torch

from stratagem_model import serve
from stratagem_model.config import ModelConfig
from stratagem_model.inference import KVCache, forward_into, slide_keep
from stratagem_model.model import StratagemLM
from stratagem_model.tokenizer import ByteTokenizer


def _model(context=32, seed=7):
    torch.manual_seed(seed)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=context, d_model=24, n_heads=4, n_layers=2)).eval()


def test_set_aside_cache_matches_full_forward_one_token_at_a_time():
    model = _model()
    tokens = torch.randint(3, 259, (1, 12))
    full, _ = model(tokens)
    cache = KVCache(model)
    logits, _ = forward_into(model, tokens[:, :5], cache)
    torch.testing.assert_close(logits, full[:, :5], rtol=1e-5, atol=1e-5)
    for position in range(5, 12):
        logits, _ = forward_into(model, tokens[:, position:position + 1], cache)
        torch.testing.assert_close(logits[:, -1], full[:, position], rtol=1e-5, atol=1e-5)
    assert cache.length == 12 and cache.free == 20


def test_set_aside_cache_takes_a_chunk_after_earlier_tokens():
    model = _model()
    tokens = torch.randint(3, 259, (1, 10))
    full, _ = model(tokens)
    cache = KVCache(model)
    forward_into(model, tokens[:, :4], cache)
    logits, _ = forward_into(model, tokens[:, 4:], cache)
    torch.testing.assert_close(logits, full[:, 4:], rtol=1e-5, atol=1e-5)


def test_set_aside_cache_refuses_more_than_the_window_and_resets():
    model = _model(context=4)
    cache = KVCache(model)
    forward_into(model, torch.tensor([[3, 4, 5, 6]]), cache)
    with pytest.raises(ValueError, match="context_length"):
        forward_into(model, torch.tensor([[7]]), cache)
    cache.reset()
    logits, _ = forward_into(model, torch.tensor([[7]]), cache)
    assert logits.shape == (1, 1, 259) and cache.length == 1


class _NoStop(ByteTokenizer):
    eos_id = -1  # never stop early, so the answer runs past the window


def test_long_answer_rereads_the_window_rarely_not_every_token(monkeypatch):
    model = _model(context=32)
    reads = []
    real = serve.forward_into

    def counting(m, ids, cache):
        reads.append(ids.size(1))
        return real(m, ids, cache)

    monkeypatch.setattr(serve, "forward_into", counting)
    text, prompt_tokens, completion_tokens = serve._sample(model, _NoStop(), list(range(3, 23)), max_tokens=100,
                                                           temperature=0)
    assert prompt_tokens == 20 and completion_tokens == 100
    long_reads = [size for size in reads if size > 1]
    # The prompt, then one re-read each time a quarter of the window frees up.
    assert long_reads[0] == 20
    assert all(size == slide_keep(32) for size in long_reads[1:])
    assert len(long_reads) <= 1 + 100 // (32 // 4) + 1
    assert sum(reads) < 100 * 32 // 3


def test_greedy_answer_is_the_same_as_reading_everything_each_time():
    model = _model(context=64)
    prompt = list(range(3, 13))
    text, _, count = serve._sample(model, _NoStop(), prompt, max_tokens=20, temperature=0)
    tokens = torch.tensor([prompt])
    expected = []
    for _ in range(20):
        logits, _ = model(tokens)
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        expected.append(int(next_id))
        tokens = torch.cat((tokens, next_id), dim=1)
    assert text == _NoStop().decode(expected) and count == 20


def _chat(turns):
    messages = [{"role": "system", "content": "Be kind."}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"question {index} " + "x" * 40})
        messages.append({"role": "assistant", "content": f"answer {index} " + "y" * 40})
    messages.append({"role": "user", "content": "newest question?"})
    return messages


def test_long_chat_drops_oldest_turns_and_leaves_room_for_the_answer():
    tokenizer = ByteTokenizer()
    def encode(kept, chars, query):
        return serve.encode_chat_prompt(kept, tokenizer, file_chars=chars, query=query)

    ids = serve.fit_conversation(encode, _chat(20), 512, 100)
    text = tokenizer.decode(ids)
    assert len(ids) <= 512 - 100
    assert "Be kind." in text and "newest question?" in text
    assert "question 0 " not in text and "answer 19 " in text
    assert text.index("<user>") < text.index("<assistant>")  # starts again on a user turn


def test_short_chat_is_left_alone():
    tokenizer = ByteTokenizer()
    messages = _chat(1)
    def encode(kept, chars, query):
        return serve.encode_chat_prompt(kept, tokenizer, file_chars=chars, query=query)

    assert serve.fit_conversation(encode, messages, 2048, 256) == serve.encode_chat_prompt(messages, tokenizer)


def test_trim_never_leaves_a_tool_result_without_its_call():
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": None, "tool_calls": [{"name": "calculator", "arguments": {}}]},
        {"role": "tool", "content": "5"},
        {"role": "assistant", "content": "It is 5."},
        {"role": "user", "content": "new"},
    ]
    assert serve.trim_history(messages, 1) == [messages[-1]]
    assert serve.trim_history(messages, 0) is messages


def test_generate_completion_handles_a_chat_longer_than_the_window():
    model = _model(context=128)
    text, prompt_tokens, completion_tokens = serve.generate_completion(
        model, ByteTokenizer(), _chat(10), max_tokens=40, temperature=0)
    assert prompt_tokens <= 128 - 32
    assert isinstance(text, str) and 0 <= completion_tokens <= 40

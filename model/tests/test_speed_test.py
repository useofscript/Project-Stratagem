import torch

from stratagem_model import speed_test
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM


def test_speed_test_times_every_chat_and_writes_a_summary():
    torch.manual_seed(0)
    model = StratagemLM(ModelConfig(vocab_size=300, context_length=64, d_model=16, n_heads=2, n_layers=1)).eval()
    report = speed_test.run(model, answer_tokens=24, old_way_tokens=4)
    assert set(report["chats"]) == {"short chat", "long chat, cut to fit", "full window, answer keeps going"}
    for chat in report["chats"].values():
        assert chat["first_word_seconds"] >= 0 and chat["tokens_per_second"] > 0
    assert report["full_window_speedup"] > 0 and report["answer_memory_mb"] >= 0
    markdown = speed_test.summary_markdown(report)
    assert "Time to first word" in markdown and "faster" in markdown


def test_speed_test_times_answers_through_the_chat_server():
    torch.manual_seed(0)
    model = StratagemLM(ModelConfig(vocab_size=300, context_length=64, d_model=16, n_heads=2, n_layers=1)).eval()
    for nodelay in (True, False):
        timing = speed_test.time_through_server(model, 8, nodelay=nodelay, repeats=1)
        assert 0 <= timing["first_word_seconds"] < 30 and timing["longest_gap_seconds"] >= 0
    report = speed_test.run(model, answer_tokens=8, old_way_tokens=2)
    assert report["through_server"]["first_word_seconds"] >= 0
    assert "longest wait between two words" in speed_test.summary_markdown(report)


def test_chat_server_sends_each_word_at_once():
    import threading

    from stratagem_model import serve
    from stratagem_model.tokenizer import ByteTokenizer

    handler = serve.make_handler(None, ByteTokenizer(), threading.Lock(), "")
    assert handler.disable_nagle_algorithm is True

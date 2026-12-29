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

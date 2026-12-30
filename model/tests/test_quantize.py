import pytest
import torch

from stratagem_model import quantize, serve
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM
from stratagem_model.tokenizer import ByteTokenizer


def _model():
    torch.manual_seed(0)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=128, d_model=64, n_heads=4, n_layers=2)).eval()


def test_cpu_gets_a_checked_8bit_copy_that_still_answers():
    model, tokenizer = _model(), ByteTokenizer()
    chosen, info = quantize.for_answering(model, tokenizer, "int8")
    assert info["weights"] == "int8" and quantize.is_int8(chosen)
    assert not quantize.is_int8(model)  # the normal copy is left as it was
    assert info["int8_loss"] <= info["normal_loss"] * quantize.MAX_RATIO + quantize.MAX_EXTRA
    assert quantize.weight_bytes(chosen) < quantize.weight_bytes(model)
    text, _, completion = serve.generate_completion(chosen, tokenizer, [{"role": "user", "content": "hi"}],
                                                    max_tokens=6, temperature=0)
    assert completion >= 1 or text == ""
    assert serve.warm_up(chosen) >= 0


def test_8bit_answers_match_the_normal_copy_closely():
    model, tokenizer = _model(), ByteTokenizer()
    small = quantize.int8_copy(model)
    tokens = torch.tensor([[tokenizer.bos_id] + tokenizer.encode("The library opens at nine.")])
    with torch.inference_mode():
        normal, _ = model(tokens)
        quick, _ = small(tokens)
    agree = (normal.argmax(-1) == quick.argmax(-1)).float().mean().item()
    assert agree > 0.8


def test_worse_8bit_copy_is_not_used(monkeypatch):
    model, tokenizer = _model(), ByteTokenizer()
    losses = iter([2.0, 2.5])  # normal, then 8-bit
    monkeypatch.setattr(quantize, "probe_loss", lambda *_: next(losses))
    chosen, info = quantize.for_answering(model, tokenizer)
    assert chosen is model and info["weights"] == "float32" and "worse" in info["note"]


def test_missing_8bit_support_keeps_the_normal_copy(monkeypatch):
    model = _model()

    def broken(_):
        raise RuntimeError("no quantized engine")

    monkeypatch.setattr(quantize, "int8_copy", broken)
    chosen, info = quantize.for_answering(model, ByteTokenizer())
    assert chosen is model and "not available" in info["note"]


def test_off_and_half_precision_keep_the_normal_copy():
    model = _model()
    assert quantize.for_answering(model, ByteTokenizer(), "off")[0] is model
    half = _model().to(torch.bfloat16)
    chosen, info = quantize.for_answering(half, ByteTokenizer())
    assert chosen is half and "full-precision" in info["note"]
    with pytest.raises(ValueError):
        quantize.for_answering(model, ByteTokenizer(), "int4")


def test_health_reports_the_8bit_copy():
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    small, _ = quantize.for_answering(_model(), ByteTokenizer(), "int8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(small, ByteTokenizer(), threading.Lock(), ""))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/health") as response:
            assert json.loads(response.read())["weights"] == "int8"
    finally:
        server.shutdown()
        server.server_close()


def test_auto_skips_an_8bit_copy_that_isnt_faster(monkeypatch):
    model = _model()
    times = iter([1.0, 1.2])  # normal, then 8-bit
    monkeypatch.setattr(quantize, "decode_seconds", lambda _: next(times))
    chosen, info = quantize.for_answering(model, ByteTokenizer())
    assert chosen is model and "not faster" in info["note"]
    times = iter([1.0, 0.5])
    chosen, info = quantize.for_answering(model, ByteTokenizer())
    assert quantize.is_int8(chosen) and info["speedup"] == 2.0 and "2.0x faster" in info["note"]


def test_decode_timing_runs():
    assert quantize.decode_seconds(_model(), steps=4, repeats=1) > 0

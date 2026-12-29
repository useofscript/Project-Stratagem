import subprocess
import sys

import torch

from stratagem_model.stratagem_bpe import StratagemBPE

TEXT = ("Stratagem reads books and code. It learns words, not letters. " * 40 + "\n") * 30


def run(args):
    result = subprocess.run([sys.executable, "-m", "stratagem_model.train", *args],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_training_with_the_word_splitter_uses_the_token_cache_and_resumes(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    StratagemBPE.train(TEXT, 320).save(tokenizer_path)
    out = tmp_path / "ckpt"
    common = ["--data", str(corpus), "--tokenizer", str(tokenizer_path), "--token-cache-dir", str(tmp_path / "cache"),
              "--out", str(out), "--context", "32", "--width", "16", "--heads", "2", "--layers", "1",
              "--batch-size", "4", "--grad-accum", "2", "--checkpoint-every", "3", "--weight-decay", "0.1",
              "--fit-memory", "--warmup-steps", "2", "--total-steps", "20"]
    first = run([*common, "--steps", "3"])
    assert "Word pieces in corpus.txt" in first and "reading window 32 tokens" in first
    assert len(list((tmp_path / "cache").glob("*.tokens"))) == 1
    second = run([*common, "--steps", "2", "--resume"])
    assert "Resumed from global step 3" in second and "encoding" not in second
    state = torch.load(out / "training_state.pt", weights_only=True)
    assert state["step"] == 5
    assert state["config"]["vocab_size"] <= 320
    assert state["training_options"]["weight_decay"] == 0.1
    assert state["training_options"]["effective_batch"] == 8
    groups = state["optimizer"]["param_groups"]
    assert [group["weight_decay"] for group in groups] == [0.1, 0.0]


def test_new_training_text_carries_on_the_step_count(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    tokenizer_path = tmp_path / "tok.json"
    StratagemBPE.train(TEXT, 320).save(tokenizer_path)
    shape = ["--tokenizer", str(tokenizer_path), "--token-cache-dir", str(tmp_path / "cache"), "--context", "32",
             "--width", "16", "--heads", "2", "--layers", "1", "--batch-size", "4", "--checkpoint-every", "3",
             "--warmup-steps", "2", "--total-steps", "20"]
    run(["--data", str(corpus), "--out", str(tmp_path / "old"), "--steps", "6", *shape])
    corpus.write_text(TEXT + "New maths text: 12 x 7 = 84.\n" * 50, encoding="utf-8")
    log = run(["--data", str(corpus), "--out", str(tmp_path / "new"), "--steps", "2", "--init-from",
               str(tmp_path / "old"), "--continue-step", "6", "--rewarm-steps", "4", *shape])
    assert "Continuing the step count from 6" in log
    assert "step        7 |" in log
    state = torch.load(tmp_path / "new" / "training_state.pt", weights_only=True)
    assert state["step"] == 8

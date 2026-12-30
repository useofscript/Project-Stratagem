import os
import sys
import threading
import time

import pytest
import torch

from stratagem_model import chat_priority
from stratagem_model.chat_priority import AnsweringLock, ChatSignal, ChatYield, chat_busy
from stratagem_model.optim import train_step


def test_signal_path_follows_the_training_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("STRATAGEM_CHAT_SIGNAL", raising=False)
    monkeypatch.setenv("STRATAGEM_TRAINING_DIR", str(tmp_path))
    assert chat_priority.signal_path() == tmp_path / "chat-active"
    monkeypatch.setenv("STRATAGEM_CHAT_SIGNAL", str(tmp_path / "other"))
    assert chat_priority.signal_path() == tmp_path / "other"


def test_chat_busy_only_while_the_file_is_fresh(tmp_path):
    path = tmp_path / "chat-active"
    assert not chat_busy(path)
    path.touch()
    assert chat_busy(path)
    old = time.time() - 60
    os.utime(path, (old, old))
    assert not chat_busy(path)
    future = time.time() + 3600  # a clock change must not pause training forever
    os.utime(path, (future, future))
    assert not chat_busy(path)


def test_answering_keeps_the_file_fresh_and_ends_quietly(tmp_path):
    path = tmp_path / "nested" / "chat-active"
    signal = ChatSignal(path, heartbeat=0.05)
    with signal.answering():
        assert chat_busy(path, quiet=0.5)
        with signal.answering():  # two answers at once (the app and a shared app) are fine
            time.sleep(0.3)
        assert chat_busy(path, quiet=0.2)  # the heartbeat kept it fresh
        assert signal._thread is not None
    assert signal._thread is None
    assert chat_busy(path, quiet=0.5)  # the quiet time starts at the end of the answer


def test_answering_never_fails_when_the_file_cant_be_written(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    signal = ChatSignal(blocker / "chat-active", heartbeat=0.05)
    with signal.answering():
        pass
    assert "answers still work" in capsys.readouterr().out


def test_disabled_signal_writes_nothing(tmp_path):
    path = tmp_path / "chat-active"
    with ChatSignal(path, enabled=False).answering():
        pass
    assert not path.exists()


def test_training_waits_until_chat_is_quiet(tmp_path):
    path = tmp_path / "chat-active"
    signal = ChatSignal(path, heartbeat=0.05)
    logs = []
    waiter = ChatYield(path, quiet=0.2, poll=0.02, log=logs.append)
    assert waiter.wait() == 0.0  # nobody chatting: no wait at all

    def chat():
        with signal.answering():
            time.sleep(0.4)

    thread = threading.Thread(target=chat)
    thread.start()
    time.sleep(0.05)
    started = time.monotonic()
    waited = waiter.wait()
    thread.join()
    # Waited for the answer (about 0.35 s left) and the quiet time after it (0.2 s).
    assert waited >= 0.4
    assert time.monotonic() - started >= 0.4
    assert not chat_busy(path, quiet=0.2)
    assert waiter.pauses == 1 and logs and "waiting" in logs[0]
    assert "1 time" in waiter.summary()


def test_a_wait_stops_at_the_session_deadline_and_the_cap(tmp_path):
    path = tmp_path / "chat-active"
    signal = ChatSignal(path, heartbeat=0.02)
    with signal.answering():
        at_deadline = ChatYield(path, quiet=1, poll=0.01, deadline=time.monotonic() + 0.1, log=lambda _: None)
        assert 0.05 < at_deadline.wait() < 0.6
        capped = []
        long_chat = ChatYield(path, quiet=1, poll=0.01, max_wait=0.1, log=capped.append)
        assert long_chat.wait() < 0.6
        assert any("carries on" in line for line in capped)
        assert ChatYield(path, enabled=False).wait() == 0.0


def test_switching_it_off(monkeypatch):
    class Args:
        no_chat_priority = False

    monkeypatch.delenv("STRATAGEM_CHAT_PRIORITY", raising=False)
    assert chat_priority.enabled_from(Args())
    monkeypatch.setenv("STRATAGEM_CHAT_PRIORITY", "0")
    assert not chat_priority.enabled_from(Args())
    monkeypatch.delenv("STRATAGEM_CHAT_PRIORITY")
    Args.no_chat_priority = True
    assert not chat_priority.enabled_from(Args())


def test_answering_lock_marks_chat_busy_and_still_serializes(tmp_path):
    path = tmp_path / "chat-active"
    lock = AnsweringLock(ChatSignal(path, heartbeat=0.05))
    inside = []

    def answer(name):
        with lock:
            inside.append(name)
            assert chat_busy(path, quiet=0.5)
            time.sleep(0.05)
            inside.append(name)

    threads = [threading.Thread(target=answer, args=(n,)) for n in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert inside in (["a", "a", "b", "b"], ["b", "b", "a", "a"])
    assert lock.signal._thread is None


def test_train_step_checks_before_each_micro_batch():
    model = torch.nn.Linear(2, 2)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = model

        def forward(self, x, y):
            return None, ((self.inner(x) - y) ** 2).mean()

    wrapper = Model()
    optimizer = torch.optim.SGD(wrapper.parameters(), lr=0.1)
    batches = iter([(torch.ones(1, 2), torch.zeros(1, 2))] * 3)
    calls = []
    train_step(wrapper, optimizer, batches, lr=0.1, grad_accum=3, before_micro_batch=lambda: calls.append(1))
    assert len(calls) == 3


def _train(tmp_path, monkeypatch, out, signal_path, extra=()):
    from stratagem_model import train

    corpus = tmp_path / "corpus.txt"
    if not corpus.exists():
        corpus.write_text("Stratagem learns to answer quickly. " * 40, encoding="utf-8")
    monkeypatch.setenv("STRATAGEM_CHAT_SIGNAL", str(signal_path))
    monkeypatch.setattr(sys, "argv", [
        "stratagem-train", "--data", str(corpus), "--out", str(out), "--steps", "6", "--batch-size", "2",
        "--context", "16", "--layers", "1", "--width", "16", "--heads", "2", "--checkpoint-every", "100",
        "--grad-accum", "2", *extra,
    ])
    train.main()
    return torch.load(out / "model.pt", weights_only=True)["model"]


def test_waiting_for_chat_changes_nothing_in_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(chat_priority, "QUIET_SECONDS", 0.3)
    quiet_signal = tmp_path / "nobody-chatting"
    plain = _train(tmp_path, monkeypatch, tmp_path / "plain", quiet_signal)

    busy_signal = tmp_path / "chat-active"
    signal = ChatSignal(busy_signal, heartbeat=0.05)
    done = threading.Event()

    def chat():
        with signal.answering():
            done.wait(0.5)

    thread = threading.Thread(target=chat)
    thread.start()
    time.sleep(0.05)
    try:
        waited = _train(tmp_path, monkeypatch, tmp_path / "waited", busy_signal)
    finally:
        done.set()
        thread.join()
    output = capsys.readouterr().out
    assert "training is waiting" in output
    assert "Waited for chat" in output
    for key, value in plain.items():
        assert torch.equal(value, waited[key]), key  # same weights, just later


def test_no_chat_priority_flag_never_waits(tmp_path, monkeypatch, capsys):
    busy_signal = tmp_path / "chat-active"
    with ChatSignal(busy_signal, heartbeat=0.05).answering():
        _train(tmp_path, monkeypatch, tmp_path / "out", busy_signal, extra=("--no-chat-priority",))
    assert "waiting" not in capsys.readouterr().out


@pytest.mark.parametrize("module", ["sft_train", "vision_train"])
def test_other_trainers_offer_the_switch(module):
    import importlib

    source = importlib.import_module(f"stratagem_model.{module}")
    assert "chat_priority" in vars(source)

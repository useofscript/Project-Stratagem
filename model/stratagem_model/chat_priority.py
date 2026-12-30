"""Let chat answers go first when training and chat share one GPU.

Training sessions and the chat server run on the same graphics card. When
both use it at once, an answer in the app crawls. This module lets the chat
server say "I'm answering" and lets training step aside until it's done.

How it works:

- While the chat server writes an answer, it touches a small file
  (``chat-active`` in the StratagemTraining folder) about once a second.
- Training checks that file between updates, and between the smaller
  pieces of one update. If it was touched in the last few seconds
  (``QUIET_SECONDS``), training waits, leaving the card free, and carries on
  once chat has been quiet that long.

Why it's safe:

- Training only waits *between* pieces of work. Nothing in the weights, the
  optimizer or the checkpoints changes; it just starts its next piece later.
- If the chat server stops or crashes, the file goes stale within a few
  seconds and training carries on by itself.
- One wait never lasts more than ``MAX_WAIT_SECONDS``, and waiting counts
  toward a session's time limit, so a session never runs past its slot.
- Writing the file can't break chat: any problem with it is ignored.

Standard library only.
"""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

SIGNAL_NAME = "chat-active"
QUIET_SECONDS = 5.0
HEARTBEAT_SECONDS = 1.0
POLL_SECONDS = 0.25
MAX_WAIT_SECONDS = 600.0


def signal_path() -> Path:
    """Where the chat server and training meet.

    ``STRATAGEM_CHAT_SIGNAL`` names the file directly; otherwise it is
    ``chat-active`` in ``STRATAGEM_TRAINING_DIR``, or in
    ``~/StratagemTraining`` (the folder the training sessions use).
    """
    explicit = os.environ.get("STRATAGEM_CHAT_SIGNAL")
    if explicit:
        return Path(explicit)
    root = os.environ.get("STRATAGEM_TRAINING_DIR")
    return (Path(root) if root else Path.home() / "StratagemTraining") / SIGNAL_NAME


def chat_busy(path: Path, quiet: float = QUIET_SECONDS, now: float | None = None) -> bool:
    """True if the chat server touched ``path`` in the last ``quiet`` seconds."""
    try:
        touched = path.stat().st_mtime
    except OSError:
        return False
    age = (time.time() if now is None else now) - touched
    # A time far in the future (a clock change) counts as stale, not as busy forever.
    return -quiet < age < quiet


class ChatSignal:
    """The chat server's side: ``with signal.answering(): ...`` around each answer."""

    def __init__(self, path: Path | None = None, heartbeat: float = HEARTBEAT_SECONDS,
                 enabled: bool = True) -> None:
        self.path = path or signal_path()
        self.heartbeat = heartbeat
        self.enabled = enabled
        self._lock = threading.Lock()
        self._active = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._warned = False

    def touch(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch()
        except OSError as exc:
            if not self._warned:
                self._warned = True
                print(f"[StratagemNative] can't mark chat as busy for training ({type(exc).__name__}); "
                      "answers still work, training just won't pause")

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            self.touch()

    @contextmanager
    def answering(self):
        if not self.enabled:
            yield
            return
        with self._lock:
            self._active += 1
            if self._active == 1:
                self.touch()
                self._stop.clear()
                self._thread = threading.Thread(target=self._beat, name="chat-priority", daemon=True)
                self._thread.start()
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1
                thread = self._thread if self._active == 0 else None
                if thread is not None:
                    self._stop.set()
                    self._thread = None
            if thread is not None:
                thread.join()
                self.touch()  # the quiet time counts from the end of the answer


class ChatYield:
    """Training's side: call ``wait()`` between pieces of work.

    ``deadline`` is a ``time.monotonic()`` time (the session's time limit);
    a wait never goes past it, so the session can still save and end on time.
    """

    def __init__(self, path: Path | None = None, *, enabled: bool = True, quiet: float | None = None,
                 poll: float = POLL_SECONDS, max_wait: float = MAX_WAIT_SECONDS, deadline: float | None = None,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep) -> None:
        self.path = path or signal_path()
        self.enabled = enabled
        self.quiet = QUIET_SECONDS if quiet is None else quiet
        self.poll, self.max_wait, self.deadline = poll, max_wait, deadline
        self.log, self.sleep = log, sleep
        self.pauses = 0
        self.waited = 0.0

    def wait(self) -> float:
        """Wait while chat is answering. Returns the seconds waited (0 if chat is quiet)."""
        if not self.enabled or not chat_busy(self.path, self.quiet):
            return 0.0
        started = time.monotonic()
        self.pauses += 1
        if self.pauses == 1:
            self.log("Chat is answering in the app, so training is waiting for it to finish.")
        while chat_busy(self.path, self.quiet):
            now = time.monotonic()
            if now - started >= self.max_wait:
                self.log(f"Chat has been busy for {self.max_wait / 60:g} minutes; training carries on.")
                break
            if self.deadline is not None and now >= self.deadline:
                break
            self.sleep(self.poll)
        waited = time.monotonic() - started
        self.waited += waited
        return waited

    def summary(self) -> str | None:
        if not self.pauses:
            return None
        return f"Waited for chat {self.pauses} time{'s' if self.pauses != 1 else ''}, {self.waited:.0f} s in all."


def add_argument(parser) -> None:
    """``--no-chat-priority`` for the training commands (also ``STRATAGEM_CHAT_PRIORITY=0``)."""
    parser.add_argument(
        "--no-chat-priority", action="store_true",
        help="don't wait while the chat server is answering (by default training steps aside so "
             "answers in the app stay quick)",
    )


def enabled_from(args) -> bool:
    if getattr(args, "no_chat_priority", False):
        return False
    return os.environ.get("STRATAGEM_CHAT_PRIORITY", "1").strip().lower() not in {"0", "off", "false", "no"}


class AnsweringLock:
    """The chat server's one-answer-at-a-time lock that also tells training to wait.

    ``with lock:`` marks chat as busy (while waiting for the lock too), then
    takes the lock. Works anywhere a ``threading.Lock`` is used with ``with``.
    """

    def __init__(self, signal: ChatSignal, lock: threading.Lock | None = None) -> None:
        self.signal = signal
        self.lock = lock or threading.Lock()
        self._contexts = threading.local()

    def __enter__(self) -> AnsweringLock:
        context = self.signal.answering()
        context.__enter__()
        try:
            self.lock.acquire()
        except BaseException:
            context.__exit__(None, None, None)
            raise
        stack = getattr(self._contexts, "stack", None)
        if stack is None:
            stack = self._contexts.stack = []
        stack.append(context)
        return self

    def __exit__(self, *exc) -> None:
        self.lock.release()
        self._contexts.stack.pop().__exit__(None, None, None)

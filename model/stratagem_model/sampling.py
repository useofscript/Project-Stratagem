"""How the next word piece is picked, and where an answer stops.

A small model left to itself tends to repeat a phrase or ramble past the end
of a reply. These settings, the same ones OpenAI-style chat apps and roleplay
front ends send, keep answers tidier:

- ``temperature``: how adventurous the picks are (0 always takes the likeliest).
- ``top_p`` / ``top_k``: only pick from the likeliest pieces.
- ``repetition_penalty``: make pieces already in the recent text less likely.
- ``frequency_penalty`` / ``presence_penalty``: OpenAI's versions of the same,
  counted over the answer written so far.
- ``stop``: words that end the answer; they are not shown.

``Sampling()`` with no arguments picks exactly as before (plain temperature),
so the report card's scores stay comparable. The chat server's own defaults
for requests that leave a setting out are in ``SERVER_DEFAULTS``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import torch

# Ids below this are pad, start and end: never penalised, so a reply can still end.
FIRST_TEXT_ID = 3
# How far back the repetition penalty looks (word pieces, prompt included).
PENALTY_WINDOW = 512
MAX_STOPS = 8
MAX_STOP_CHARS = 120


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: tuple[str, ...] = field(default=())

    def with_temperature(self, temperature: float) -> "Sampling":
        return replace(self, temperature=temperature)


# Used by the chat server when a request leaves a setting out. A mild
# repetition penalty and nucleus sampling cut the loops small models fall into.
SERVER_DEFAULTS = Sampling(temperature=0.8, top_p=0.95, repetition_penalty=1.1)


def _number(payload: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = payload.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number from {low:g} to {high:g}")
    return float(value)


def from_request(payload: dict[str, Any], defaults: Sampling = SERVER_DEFAULTS) -> Sampling:
    """Read the sampling settings of an OpenAI-style request, checking each one."""
    top_k = payload.get("top_k", defaults.top_k)
    if top_k is None:
        top_k = defaults.top_k
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 1000:
        raise ValueError("top_k must be a whole number from 0 to 1000 (0 means off)")
    # Some front ends name the repetition penalty differently.
    repetition_key = next((key for key in ("repetition_penalty", "rep_pen", "repeat_penalty") if key in payload),
                          "repetition_penalty")
    stop = payload.get("stop")
    if stop is None:
        stops: tuple[str, ...] = defaults.stop
    elif isinstance(stop, str):
        stops = (stop,)
    elif isinstance(stop, list) and all(isinstance(item, str) for item in stop):
        stops = tuple(stop)
    else:
        raise ValueError("stop must be a string or an array of strings")
    stops = tuple(item for item in stops if item)
    if len(stops) > MAX_STOPS or any(len(item) > MAX_STOP_CHARS for item in stops):
        raise ValueError(f"stop takes at most {MAX_STOPS} strings of up to {MAX_STOP_CHARS} characters")
    return Sampling(
        temperature=_number(payload, "temperature", defaults.temperature, 0, 2),
        top_p=_number(payload, "top_p", defaults.top_p, 0.01, 1),
        top_k=top_k,
        repetition_penalty=_number(payload, repetition_key, defaults.repetition_penalty, 1, 2),
        frequency_penalty=_number(payload, "frequency_penalty", defaults.frequency_penalty, -2, 2),
        presence_penalty=_number(payload, "presence_penalty", defaults.presence_penalty, -2, 2),
        stop=stops,
    )


def adjust_logits(logits: torch.Tensor, recent: list[int], answer: list[int], sampling: Sampling) -> torch.Tensor:
    """Apply the penalties to one row of logits (shape [vocab]); returns a new tensor."""
    logits = logits.clone()
    if sampling.repetition_penalty != 1.0 and recent:
        seen = torch.tensor(sorted({i for i in recent[-PENALTY_WINDOW:] if FIRST_TEXT_ID <= i < logits.numel()}),
                            dtype=torch.long, device=logits.device)
        if seen.numel():
            values = logits[seen]
            logits[seen] = torch.where(values > 0, values / sampling.repetition_penalty,
                                       values * sampling.repetition_penalty)
    if (sampling.frequency_penalty or sampling.presence_penalty) and answer:
        counts = Counter(i for i in answer if FIRST_TEXT_ID <= i < logits.numel())
        if counts:
            ids = torch.tensor(list(counts), dtype=torch.long, device=logits.device)
            amount = torch.tensor([float(n) for n in counts.values()], device=logits.device)
            logits[ids] -= amount * sampling.frequency_penalty + sampling.presence_penalty
    return logits


def pick_next(logits: torch.Tensor, recent: list[int], answer: list[int], sampling: Sampling,
              generator: torch.Generator | None = None) -> torch.Tensor:
    """The next id as a [1, 1] tensor, from logits of shape [1, vocab]."""
    row = adjust_logits(logits[0].float(), recent, answer, sampling)
    if sampling.temperature == 0:
        return torch.argmax(row).view(1, 1)
    row = row / float(sampling.temperature)
    if 0 < sampling.top_k < row.numel():
        threshold = torch.topk(row, sampling.top_k).values[-1]
        row = row.masked_fill(row < threshold, float("-inf"))
    probs = torch.softmax(row, dim=-1)
    if sampling.top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(before >= sampling.top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return torch.multinomial(probs, 1, generator=generator).view(1, 1)


class StopFilter:
    """Passes text through to ``on_token`` until a stop word appears.

    Text that could be the start of a stop word is held back, so a stop word
    is never shown. ``text`` is everything shown (or that would be shown).
    """

    def __init__(self, stops: tuple[str, ...], on_token: Callable[[str], None] | None = None):
        self.stops = tuple(stop for stop in stops if stop)
        self.on_token = on_token
        self.text = ""
        self._held = ""
        self.stopped = False

    def feed(self, delta: str) -> bool:
        """Adds text; returns True once a stop word has been seen."""
        if self.stopped:
            return True
        if not self.stops:
            self._show(delta)
            return False
        self._held += delta
        cut = min((index for index in (self._held.find(stop) for stop in self.stops) if index >= 0), default=-1)
        if cut >= 0:
            self._show(self._held[:cut])
            self._held = ""
            self.stopped = True
            return True
        keep = self._partial_tail(self._held)
        self._show(self._held[:len(self._held) - keep])
        self._held = self._held[len(self._held) - keep:]
        return False

    def finish(self) -> str:
        """Shows any held-back text (the answer ended without a stop word)."""
        if not self.stopped and self._held:
            self._show(self._held)
            self._held = ""
        return self.text

    def _partial_tail(self, text: str) -> int:
        """Length of the longest end of ``text`` that starts some stop word."""
        best = 0
        for stop in self.stops:
            for size in range(min(len(stop) - 1, len(text)), best, -1):
                if stop.startswith(text[-size:]):
                    best = size
                    break
        return best

    def _show(self, text: str) -> None:
        if text:
            self.text += text
            if self.on_token is not None:
                self.on_token(text)

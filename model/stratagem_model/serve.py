"""Local OpenAI-compatible inference server for native Stratagem checkpoints."""
from __future__ import annotations
import argparse
import codecs
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import torch
from .chat_priority import AnsweringLock, ChatSignal
from .cpu_threads import choose_threads, parse_threads
from .config import ModelConfig
from .quantize import MODES as QUANTIZE_MODES, for_answering, is_int8
from .model import StratagemLM
from .inference import KVCache, forward_into, slide_keep
from .sampling import SERVER_DEFAULTS, Sampling, StopFilter, from_request, pick_next
from .share import LOOPBACK, ShareOptions, cors_headers, is_home_network, key_ok, normalize_messages, parse_origins
from .tokenizer_loader import load_tokenizer
from .file_input import FileInputError, decode_data_url, image_format, read_file_bytes
from .chat_format import (ASSISTANT_OPEN, CALL_TAIL, TEXT_TAIL, ReplyRouter, add_tools, call_body, call_problem,
                          found_tools, retry_messages, role_header,
                          tool_names)

MODEL_ID = "stratagem-native"
MAX_REQUEST_BYTES = 24 * 1024 * 1024
MAX_FILES_PER_REQUEST = 16

MAX_IMAGES_PER_REQUEST = 6
REPEAT_WINDOW = 40
NO_VISION = "this Stratagem checkpoint can't see images yet"

def _data_url(part: dict, index: int) -> str:
    value = part.get("image_url")
    if isinstance(value, dict):
        value = value.get("url")
    if value is None:
        value = part.get("image")
    if not isinstance(value, str) or not value.startswith("data:"):
        # Remote addresses are never fetched: the server stays offline.
        raise ValueError(f"content part {index}: pictures must be sent as base64 data URLs")
    return value

def content_pieces(content: Any, *, file_chars: int | None = None, query: str = ""
                   ) -> tuple[list[tuple[str, Any]], int]:
    """Split message content into ("text", str) and ("image", bytes) pieces. Returns (pieces, files read).

    With ``file_chars``, each text file, code file or PDF is cut down to the
    parts that best match ``query`` within that many characters.
    """
    if isinstance(content, str):
        return [("text", content)], 0
    if not isinstance(content, list) or not content:
        raise ValueError("content must be a string or a non-empty array of parts")
    pieces: list[tuple[str, Any]] = []
    files = 0
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise ValueError(f"content part {index} must be an object")
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError(f"content part {index} text must be a string")
            pieces.append(("text", text))
        elif kind == "file":
            details = part.get("file")
            if not isinstance(details, dict):
                raise ValueError(f"content part {index} file must be an object")
            files += 1
            if files > MAX_FILES_PER_REQUEST:
                raise ValueError(f"at most {MAX_FILES_PER_REQUEST} files per request")
            try:
                _, data = decode_data_url(details.get("file_data"))
                attachment = read_file_bytes(str(details.get("filename") or "file"), data)
            except FileInputError as exc:
                raise ValueError(f"content part {index}: {exc}") from exc
            if attachment.kind == "image":
                pieces.append(("image", attachment.data))
            else:
                if file_chars is not None:
                    attachment = attachment.excerpt(query, file_chars)
                pieces.append(("text", attachment.as_prompt_text()))
        elif kind in {"image_url", "input_image", "image"}:
            try:
                _, data = decode_data_url(_data_url(part, index))
            except FileInputError as exc:
                raise ValueError(f"content part {index}: {exc}") from exc
            if not image_format(data):
                raise ValueError(f"content part {index} is not a PNG, JPEG, GIF, BMP or WebP picture")
            pieces.append(("image", data))
        else:
            raise ValueError(f"content part {index} has an unsupported type")
    return pieces, files

def message_text(content: Any, *, file_chars: int | None = None, query: str = "") -> tuple[str, int]:
    """Flatten OpenAI-style message content into text. Returns (text, files read).

    Accepts a plain string, or a list of parts: ``{"type":"text"}`` and
    ``{"type":"file","file":{"filename":...,"file_data":"data:...;base64,..."}}``.
    Text files, code and PDFs become tagged ``<file>`` blocks. Pictures are
    refused here; ``encode_chat_prompt_with_images`` handles them when a
    vision checkpoint is loaded.
    """
    if isinstance(content, list) and any(isinstance(part, dict) and part.get("type") in {"image_url", "input_image", "image"}
                                         for part in content):
        raise ValueError(NO_VISION)
    pieces, files = content_pieces(content, file_chars=file_chars, query=query)
    if any(kind == "image" for kind, _ in pieces):
        raise ValueError(NO_VISION)
    return "\n".join(value for _, value in pieces), files

def latest_question(messages: Any) -> str:
    """Text the person typed in the newest user message (files and pictures left out)."""
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(part.get("text", "") for part in content
                                 if isinstance(part, dict) and part.get("type") == "text"
                                 and isinstance(part.get("text"), str))
    return ""

def count_files(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    return sum(1 for message in messages if isinstance(message, dict) and isinstance(message.get("content"), list)
               for part in message["content"] if isinstance(part, dict) and part.get("type") == "file")

def fit_files(encode, messages: list[dict[str, Any]], context_length: int):
    """Encode ``messages``; if they are too long and hold files, keep only the best-matching file parts.

    ``encode(file_chars, query)`` returns a result whose first item is the token list.
    """
    result = encode(None, "")
    files = count_files(messages)
    if len(result[0] if isinstance(result, tuple) else result) <= context_length or not files:
        return result
    query = latest_question(messages)
    budget = max(64, context_length // files)
    while True:
        result = encode(budget, query)
        size = len(result[0] if isinstance(result, tuple) else result)
        if size <= context_length or budget <= 64:
            return result
        budget = max(64, budget - (size - context_length) // files - 16)

def messages_have_images(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            for part in message["content"]:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in {"image_url", "input_image", "image"}:
                    return True
                if part.get("type") == "file":
                    pieces, _ = content_pieces([part])
                    if pieces[0][0] == "image":
                        return True
    return False

def encode_chat_prompt_with_images(messages: list[dict[str, Any]], tokenizer: Any, num_patches: int,
                                   *, file_chars: int | None = None, query: str = ""
                                   ) -> tuple[list[int], list[bool], list[bytes]]:
    """Like ``encode_chat_prompt`` but each picture becomes ``<image>`` + image positions + ``</image>``."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    ids, mask, images = [tokenizer.bos_id], [False], []

    def add(tokens: list[int], image: bool = False) -> None:
        ids.extend(tokens)
        mask.extend([image] * len(tokens))

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"message {index} has an unsupported role")
        pieces, _ = content_pieces(message.get("content"), file_chars=file_chars, query=query)
        if not any(kind == "image" or value.strip() for kind, value in pieces):
            raise ValueError(f"message {index} content must not be empty")
        add(tokenizer.encode(f"\n<{role}>\n"))
        for position, (kind, value) in enumerate(pieces):
            if position:
                add(tokenizer.encode("\n"))
            if kind == "image":
                images.append(value)
                if len(images) > MAX_IMAGES_PER_REQUEST:
                    raise ValueError(f"at most {MAX_IMAGES_PER_REQUEST} pictures per request")
                add(tokenizer.encode("<image>\n"))
                add([tokenizer.pad_id] * num_patches, image=True)
                add(tokenizer.encode("\n</image>"))
            else:
                add(tokenizer.encode(value))
        add([tokenizer.eos_id])
    add(tokenizer.encode("\n<assistant>\n"))
    return ids, mask, images

def _token_bytes(tokenizer: Any, token_id: int) -> bytes:
    if hasattr(tokenizer, "token_bytes"):
        return tokenizer.token_bytes[token_id - 3] if 3 <= token_id < tokenizer.vocab_size else b""
    return bytes([token_id - 3]) if 3 <= token_id < tokenizer.vocab_size else b""

@torch.inference_mode()
def generate_with_images(vlm: Any, tokenizer: Any, messages: list[dict[str, Any]], *, max_tokens: int = 128,
                         temperature: float = 0.8, on_token=None,
                         sampling: Sampling | None = None) -> tuple[str, int, int]:
    """Answer a conversation that contains pictures, using a trained vision checkpoint."""
    sampling = sampling or Sampling(temperature=temperature)
    stop_filter = StopFilter(sampling.stop, on_token)
    from .describe import repeat_window
    from .vision import pixels_from_uint8, trim_repeat

    window = repeat_window(tokenizer)
    from .vision_data import load_image

    context = vlm.language_model.config.context_length
    ids, mask, images = fit_files(
        lambda chars, query: encode_chat_prompt_with_images(messages, tokenizer, vlm.config.num_patches,
                                                            file_chars=chars, query=query),
        messages, context - 1)
    if len(ids) >= context:
        # Drop the oldest text, but never part of a picture.
        cut = len(ids) - (context - 1)
        if cut > mask.index(True):
            raise ValueError(f"this conversation with pictures is longer than the model's {context}-token context; "
                             "send fewer pictures or less text")
        ids, mask = ids[cut:], mask[cut:]
    device = next(vlm.parameters()).device
    pixels = pixels_from_uint8(torch.stack([load_image(data, vlm.config.image_size) for data in images])).to(device)
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    image_mask = torch.tensor([mask], dtype=torch.bool, device=device)
    prompt_tokens = len(ids)
    generated: list[int] = []
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    streamed = 0

    def emit(token_id: int) -> None:
        if on_token is not None or sampling.stop:
            delta = utf8_decoder.decode(_token_bytes(tokenizer, token_id), final=False)
            if delta:
                stop_filter.feed(delta)

    vlm.eval()
    try:
        for _ in range(max_tokens):
            if tokens.size(1) >= context:
                break
            logits, _ = vlm(tokens, image_mask, pixels)
            next_id = pick_next(logits[:, -1, :], ids + generated, generated, sampling).to(tokens.device)
            token_id = int(next_id.item())
            if token_id == tokenizer.eos_id:
                break
            generated.append(token_id)
            generated, looped = trim_repeat(generated, window)
            if looped:
                break
            # Stream with a short delay so a loop that gets cut is never shown.
            while streamed < len(generated) - window:
                emit(generated[streamed])
                streamed += 1
            if stop_filter.stopped:
                break
            tokens = torch.cat((tokens, next_id), dim=1)
            image_mask = torch.cat((image_mask, torch.zeros_like(next_id, dtype=torch.bool)), dim=1)
    finally:
        for token_id in generated[streamed:]:
            emit(token_id)
        if on_token is not None or sampling.stop:
            tail = utf8_decoder.decode(b"", final=True)
            if tail:
                stop_filter.feed(tail)
            stop_filter.finish()
    text = stop_filter.text if sampling.stop else tokenizer.decode(generated)
    return text, prompt_tokens, len(generated)

def encode_chat_prompt(messages: list[dict[str, Any]], tokenizer: Any, *, file_chars: int | None = None,
                       query: str = "", tools: list[Any] | None = None) -> list[int]:
    """The prompt in the shared chat format (see chat_format).

    Without tools the prompt ends with ``\n<assistant>\n``, so the model
    answers. With tools it ends with ``\n<assistant`` and the model chooses
    between an answer and a tool call.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be an array")
    ids = [tokenizer.bos_id]
    for index, message in enumerate(add_tools(messages, tools) if tools else messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"message {index} has an unsupported role")
        if role == "assistant" and message.get("tool_calls"):
            text = CALL_TAIL + call_body(message["tool_calls"])
            ids.extend(tokenizer.encode(ASSISTANT_OPEN + text))
            ids.append(tokenizer.eos_id)
            continue
        content, _ = message_text(content, file_chars=file_chars, query=query)
        if not content.strip():
            raise ValueError(f"message {index} content must not be empty")
        ids.extend(tokenizer.encode(role_header(role)))
        ids.extend(tokenizer.encode(content))
        ids.append(tokenizer.eos_id)
    ids.extend(tokenizer.encode(ASSISTANT_OPEN if tools else ASSISTANT_OPEN + TEXT_TAIL))
    return ids

@torch.inference_mode()
def generate_completion(model: StratagemLM, tokenizer: Any, messages: list[dict[str, Any]],
                        *, max_tokens: int = 128, temperature: float = 0.8, on_token=None,
                        vision: tuple[Any, Any] | None = None,
                        sampling: Sampling | None = None) -> tuple[str, int, int]:
    """``vision`` is an optional (StratagemVLM, tokenizer) pair used for messages with pictures.

    ``sampling`` sets top-p, penalties and stop words (see sampling.py); without
    it only ``temperature`` is used, exactly as before.
    """
    sampling = sampling or Sampling(temperature=temperature)
    _check_sampling(max_tokens, sampling.temperature)
    if messages_have_images(messages):
        if vision is None:
            raise ValueError(NO_VISION)
        vlm, vision_tokenizer = vision
        return generate_with_images(vlm, vision_tokenizer, messages, max_tokens=max_tokens,
                                    on_token=on_token, sampling=sampling)
    input_ids = fit_conversation(
        lambda kept, chars, query: encode_chat_prompt(kept, tokenizer, file_chars=chars, query=query),
        messages, model.config.context_length, max_tokens)
    return _sample(model, tokenizer, input_ids, max_tokens=max_tokens, temperature=sampling.temperature,
                   on_token=on_token, sampling=sampling)


# Longest answer a request may ask for (word pieces). Long answers slide the
# model's window along, so this can be as large as the window itself.
MAX_ANSWER_TOKENS = 2048


def _check_sampling(max_tokens: Any, temperature: Any) -> None:
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= MAX_ANSWER_TOKENS:
        raise ValueError(f"max_tokens must be an integer from 1 to {MAX_ANSWER_TOKENS}")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")


# Extra tries when the model writes a tool call that can't be used.
MAX_CALL_RETRIES = 2


@torch.inference_mode()
def generate_reply(model: StratagemLM, tokenizer: Any, messages: list[dict[str, Any]], tools: list[Any],
                   *, max_tokens: int = 128, temperature: float = 0.8, on_token=None,
                   call_retries: int = MAX_CALL_RETRIES, sampling: Sampling | None = None) -> dict[str, Any]:
    """One assistant turn when tools are offered: an answer or tool calls.

    Returns ``{"content": str | None, "tool_calls": list | None, "prompt_tokens", "completion_tokens",
    "call_retries"}``. Answer text is streamed through ``on_token``; a tool call is never streamed.

    A broken call (not valid JSON, a tool that wasn't offered, a missing
    required argument) is never run. The model is told what was wrong and
    gets up to ``call_retries`` more tries, a little less randomly each
    time (greedy decoding stays greedy); nothing from a failed try is streamed. If it still can't write a
    usable call, the user sees a short note instead of the broken JSON.
    """
    sampling = sampling or Sampling(temperature=temperature)
    _check_sampling(max_tokens, sampling.temperature)
    if messages_have_images(messages):
        raise ValueError("tools can't be used together with pictures yet")
    # Tools find_tools listed earlier in the chat can be called too, though only
    # find_tools and remember are in the request's list (the desktop app's way).
    offered_names = tool_names(tools)
    usable = list(tools) + [tool for tool in found_tools(messages) if tool["name"] not in offered_names]
    offered = tool_names(usable)
    history, retries, prompt_total, completion_total = messages, 0, 0, 0
    while True:
        input_ids = fit_conversation(
            lambda kept, chars, query: encode_chat_prompt(kept, tokenizer, file_chars=chars, query=query, tools=tools),
            history, model.config.context_length, max_tokens)
        router = ReplyRouter(on_token)
        _, prompt_tokens, completion_tokens = _sample(model, tokenizer, input_ids, max_tokens=max_tokens,
                                                      temperature=sampling.temperature, on_token=router.feed,
                                                      sampling=sampling)
        prompt_total += prompt_tokens
        completion_total += completion_tokens
        problem = call_problem(router.text, usable)
        if problem is not None and retries < call_retries:
            retries += 1
            history = retry_messages(history, problem[0])
            if sampling.temperature > 0:
                sampling = sampling.with_temperature(max(0.1, round(sampling.temperature * 0.7, 3)))
            continue
        break
    result = {"prompt_tokens": prompt_total, "completion_tokens": completion_total, "call_retries": retries}
    if problem is not None and problem[1]:
        kind, value = router.finish(emit=False)
        unknown = [call["name"] for call in value if call["name"] not in offered] if kind == "tool_calls" else []
        if unknown:
            text = f"(Stratagem tried to use a tool that isn't available: {', '.join(unknown)})"
        elif call_retries == 0:
            text = value  # no second tries asked for: the broken call is shown as written, as before
        else:
            text = f"(Stratagem tried to use a tool, but wrote the call wrong: {problem[0]})"
        if on_token is not None:
            on_token(text)
        return {"content": text, "tool_calls": None, **result}
    kind, value = router.finish()
    if kind == "tool_calls":
        return {"content": None, "tool_calls": value, **result}
    return {"content": value, "tool_calls": None, **result}


def _sample(model: StratagemLM, tokenizer: Any, input_ids: list[int], *, max_tokens: int,
            temperature: float = 0.8, on_token=None, sampling: Sampling | None = None) -> tuple[str, int, int]:
    sampling = sampling or Sampling(temperature=temperature)
    stop_filter = StopFilter(sampling.stop, on_token)
    context = model.config.context_length
    history = list(input_ids)[-context:]
    prompt_tokens = len(history)
    device = next(model.parameters()).device
    generated: list[int] = []
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    was_training = model.training
    model.eval()
    cache = KVCache(model)
    try:
        logits, _ = forward_into(model, torch.tensor([history], dtype=torch.long, device=device), cache)
        for step in range(max_tokens):
            next_id = pick_next(logits[:, -1, :], history, generated, sampling).to(device)
            token_id = int(next_id.item())
            if token_id == tokenizer.eos_id:
                break
            generated.append(token_id)
            history.append(token_id)
            if on_token is not None or sampling.stop:
                delta = utf8_decoder.decode(_token_bytes(tokenizer, token_id), final=False)
                if delta and stop_filter.feed(delta):
                    break
            if step + 1 < max_tokens:
                if cache.free:
                    logits, _ = forward_into(model, next_id, cache)
                else:
                    # The window is full: keep the newest three quarters and read them again
                    # once, then go back to one cheap step per token.
                    cache.reset()
                    recent = torch.tensor([history[-slide_keep(context):]], dtype=torch.long, device=device)
                    logits, _ = forward_into(model, recent, cache)
    finally:
        try:
            if on_token is not None or sampling.stop:
                tail = utf8_decoder.decode(b"", final=True)
                if tail:
                    stop_filter.feed(tail)
                stop_filter.finish()
        finally:
            model.train(was_training)
    text = stop_filter.text if stop_filter.stopped else tokenizer.decode(generated)
    return text, prompt_tokens, len(generated)


def answer_room(context_length: int, max_tokens: int) -> int:
    """Tokens kept free for the answer when a long chat is cut down to fit."""
    return max(1, min(max_tokens, context_length // 4))


def _keeps(message: Any) -> bool:
    return isinstance(message, dict) and message.get("role") == "system"


def _newest_user(messages: list[Any]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], dict) and messages[index].get("role") == "user":
            return index
    return len(messages) - 1


def trim_history(messages: list[Any], drop: int) -> list[Any]:
    """``messages`` without its ``drop`` oldest turns.

    System messages, the newest user message and everything after it always
    stay. After the cut the history starts again at a user message, so a tool
    result is never left without the call that asked for it.
    """
    if drop <= 0 or not isinstance(messages, list):
        return messages
    removable = [index for index, message in enumerate(messages[:_newest_user(messages)]) if not _keeps(message)]
    removed = set(removable[:drop])
    for index in removable[drop:]:
        if isinstance(messages[index], dict) and messages[index].get("role") == "user":
            break
        removed.add(index)
    return [message for index, message in enumerate(messages) if index not in removed]


def fit_conversation(encode, messages: list[Any], context_length: int, max_tokens: int) -> list[int]:
    """Prompt tokens for ``messages`` that leave room for the answer.

    ``encode(messages, file_chars, query)`` returns the token list. A chat
    that is too long first gets shorter file excerpts, then loses its oldest
    turns (system notes and the newest question stay) until a little room is
    left for the answer. If even the newest question doesn't leave that room,
    the prompt may fill the whole window, and only as a last resort is the
    start of what is left cut off.
    """
    budget = max(1, context_length - answer_room(context_length, max_tokens))

    def attempt(drop: int, limit: int) -> list[int]:
        kept = trim_history(messages, drop)
        return fit_files(lambda chars, query: encode(kept, chars, query), kept, limit)

    ids = attempt(0, budget)
    if len(ids) <= budget or not isinstance(messages, list):
        return ids
    removable = sum(1 for message in messages[:_newest_user(messages)] if not _keeps(message))
    for limit in (budget, context_length):
        low, high, best = 0 if limit != budget else 1, removable, None
        while low <= high:  # fewest dropped turns that fit
            middle = (low + high) // 2
            candidate = attempt(middle, limit)
            if len(candidate) <= limit:
                best, high = candidate, middle - 1
            else:
                low = middle + 1
        if best is not None:
            return best
    return attempt(removable, context_length)[-context_length:]

PRECISIONS = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def pick_precision(precision: str, device: torch.device, *, bf16_supported: bool | None = None) -> torch.dtype:
    """The number format to run in. ``auto`` is half precision on a GPU and full precision on the CPU.

    bfloat16 is picked on GPUs that support it (RTX 30xx and newer, including
    the 5070) because it keeps float32's range; older GPUs get float16.
    """
    if precision in PRECISIONS:
        return PRECISIONS[precision]
    if precision != "auto":
        raise ValueError("precision must be auto, float32, bfloat16 or float16")
    if device.type != "cuda":
        return torch.float32
    if bf16_supported is None:
        bf16_supported = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if bf16_supported else torch.float16


def load_model(checkpoint: str | Path, device_name: str = "auto", precision: str = "float32"):
    """Load a checkpoint. With ``device_name="auto"`` a GPU is used when one works, otherwise the CPU.

    ``precision`` defaults to float32 so evaluation numbers stay comparable;
    the chat server asks for ``auto``.
    """
    directory = Path(checkpoint)
    config = ModelConfig.load(directory / "config.json")
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer vocabulary does not match model configuration")
    # Read the weights into normal memory first so a GPU never holds two copies.
    state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError("checkpoint does not contain a valid model state")
    model = StratagemLM(config)
    model.load_state_dict(state["model"])
    model.eval()
    del state
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    try:
        model.to(device=device, dtype=pick_precision(precision, device))
    except (RuntimeError, AssertionError) as exc:
        if device_name != "auto" or device.type == "cpu":
            raise
        # The GPU is busy, full or its driver is missing: answer on the CPU instead.
        print(f"[StratagemNative] the GPU couldn't load the model ({type(exc).__name__}); using the CPU")
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        device = torch.device("cpu")
        model.to(dtype=pick_precision(precision, device))
    return model, tokenizer, device


@torch.inference_mode()
def warm_up(model: StratagemLM) -> float:
    """Run a few tokens once at start-up so the first real answer doesn't pay GPU set-up costs.

    Returns the seconds it took.
    """
    started = time.perf_counter()
    device = next(model.parameters()).device
    cache = KVCache(model)
    length = min(8, model.config.context_length - 1)
    logits, _ = forward_into(model, torch.full((1, length), 3, dtype=torch.long, device=device), cache)
    forward_into(model, logits[:, -1:].float().argmax(-1), cache)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started


def describe_device(model: StratagemLM) -> str:
    parameter = next(model.parameters())
    return f"{parameter.device} ({str(parameter.dtype).removeprefix('torch.')})"

def make_handler(model: StratagemLM, tokenizer: Any, model_lock: threading.Lock, api_key: str,
                 vision: tuple[Any, Any] | None = None, share: ShareOptions | None = None):
    """``share`` makes this the address for other apps (see share.py): the share
    key is always required, browser sites may call it, and any model name works."""
    vision_kwargs = {"vision": vision} if vision is not None else {}
    class Handler(BaseHTTPRequestHandler):
        server_version = "StratagemNative/0.1"
        # Send each streamed word the moment it's written. With Nagle's
        # algorithm on, a small write can sit waiting for the app to confirm
        # the one before it (up to 200 ms on Windows), so words came in bursts.
        disable_nagle_algorithm = True
        def end_headers(self) -> None:
            if share is not None:
                allowed = cors_headers(self.headers.get("Origin"), share.cors_origins)
                for name, value in allowed.items():
                    self.send_header(name, value)
                # Chrome asks before an https site may call an address on this PC.
                if allowed and self.headers.get("Access-Control-Request-Private-Network", "").lower() == "true":
                    self.send_header("Access-Control-Allow-Private-Network", "true")
            super().end_headers()
        def _outside_home_network(self) -> bool:
            """With lan_only, refuse devices outside the home network before anything else."""
            if share is None or not share.lan_only or is_home_network(str(self.client_address[0])):
                return False
            self._json(403, {"error": {"message": "Only devices on the home network may use this address",
                                       "type": "forbidden"}})
            return True
        def do_OPTIONS(self) -> None:
            if self._outside_home_network():
                return
            # A browser asks first whether a site may call; this needs no key.
            self.send_response(204 if share is not None else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        def log_message(self, fmt: str, *args: Any) -> None:
            print("[StratagemNative] " + (fmt % args))
        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        def _authorized(self) -> bool:
            if share is not None:
                return key_ok(self.headers, share.key)
            return not api_key or key_ok(self.headers, api_key)
        def do_GET(self) -> None:
            if self._outside_home_network():
                return
            if not self._authorized():
                self._json(401, {"error":{"message":"Unauthorized","type":"authentication_error"}})
                return
            path = urlparse(self.path).path
            if path == "/health":
                self._json(200, {"status":"ok","model":MODEL_ID,"device":str(next(model.parameters()).device),
                                 "precision":str(next(model.parameters()).dtype).removeprefix("torch."),
                                 "weights":"int8" if is_int8(model) else str(next(model.parameters()).dtype).removeprefix("torch."),
                                 "context_length":model.config.context_length,"pictures":vision is not None,
                                 "threads":torch.get_num_threads()})
            elif path == "/api/version":
                self._json(200, {"version":"0.1.0"})
            elif path in {"/v1/models", "/api/tags"}:
                model_record = {"id":MODEL_ID,"name":MODEL_ID,"model":MODEL_ID,"object":"model","created":0,"owned_by":"project-stratagem"}
                if path == "/api/tags":
                    self._json(200, {"models":[{"name":MODEL_ID,"model":MODEL_ID,"modified_at":"1970-01-01T00:00:00Z","size":0,"details":{"family":"stratagem","parameter_size":"experimental"}}]})
                else:
                    self._json(200, {"object":"list","data":[model_record]})
            else:
                self._json(404, {"error":{"message":"Not found","type":"not_found"}})
        def do_POST(self) -> None:
            if self._outside_home_network():
                return
            if not self._authorized():
                self._json(401, {"error":{"message":"Unauthorized","type":"authentication_error"}})
                return
            path = urlparse(self.path).path
            if path == "/api/show":
                try:
                    length = int(self.headers.get("Content-Length","0"))
                    payload = json.loads(self.rfile.read(length)) if 0 < length <= 16384 else {}
                    if not isinstance(payload, dict):
                        raise ValueError("request body must be a JSON object")
                    if payload.get("name") != MODEL_ID and payload.get("model") != MODEL_ID:
                        self._json(404, {"error":{"message":"Unknown model","type":"model_not_found"}})
                        return
                    self._json(200, {"modelfile":"FROM stratagem-native","details":{"family":"stratagem"},"model_info":{"general.architecture":"stratagem","stratagem.context_length":model.config.context_length}})
                except (ValueError, TypeError, json.JSONDecodeError):
                    self._json(400, {"error":{"message":"Invalid model details request","type":"invalid_request_error"}})
                return
            if path != "/v1/chat/completions":
                self._json(404, {"error":{"message":"Not found","type":"not_found"}})
                return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise ValueError("request body must be between 1 byte and 24 MiB")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                stream = payload.get("stream", False)
                if not isinstance(stream, bool):
                    raise ValueError("stream must be a boolean")
                if share is not None:
                    payload["messages"] = normalize_messages(payload.get("messages"))
                elif payload.get("model", MODEL_ID) != MODEL_ID:
                    self._json(404, {"error":{"message":"Unknown model","type":"model_not_found"}})
                    return
                tools = payload.get("tools")
                if tools is not None and not isinstance(tools, list):
                    raise ValueError("tools must be an array")
                if tools:
                    tool_names(tools)  # rejects malformed tool lists before any output
                # Checked before any output, so a bad setting is a clear 400, not a broken stream.
                sampling = from_request(payload)
                if payload.get("max_tokens") is None:
                    payload["max_tokens"] = 128
                _check_sampling(payload["max_tokens"], sampling.temperature)
                completion_id = "chatcmpl-" + uuid.uuid4().hex
                created = int(time.time())
                if tools:
                    self._reply_with_tools(payload, tools, stream, completion_id, created, sampling)
                elif stream:
                    self.send_response(200)
                    self.send_header("Content-Type","text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control","no-cache")
                    self.send_header("X-Accel-Buffering","no")
                    self.send_header("Connection","close")
                    self.close_connection = True
                    self.end_headers()
                    def send_chunk(delta: dict[str, Any]) -> None:
                        chunk = {"id":completion_id,"object":"chat.completion.chunk","created":created,"model":MODEL_ID,
                                 "choices":[{"index":0,"delta":delta,"finish_reason":None}]}
                        self.wfile.write(("data: "+json.dumps(chunk,ensure_ascii=False)+"\n\n").encode("utf-8"))
                        self.wfile.flush()
                    send_chunk({"role":"assistant"})
                    try:
                        with model_lock:
                            generate_completion(model, tokenizer, payload.get("messages"),
                                max_tokens=payload.get("max_tokens",128), sampling=sampling,
                                on_token=lambda text: send_chunk({"content":text}), **vision_kwargs)
                        finish = {"id":completion_id,"object":"chat.completion.chunk","created":created,"model":MODEL_ID,
                                  "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
                        self.wfile.write(("data: "+json.dumps(finish)+"\n\n").encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception as exc:
                        print("[StratagemNative] streaming inference failed: "+type(exc).__name__)
                else:
                    with model_lock:
                        content, prompt_tokens, completion_tokens = generate_completion(
                            model, tokenizer, payload.get("messages"),
                            max_tokens=payload.get("max_tokens",128), sampling=sampling,
                            **vision_kwargs)
                    self._json(200, {
                        "id":completion_id,"object":"chat.completion","created":created,"model":MODEL_ID,
                        "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,
                                 "total_tokens":prompt_tokens+completion_tokens}})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._json(400, {"error":{"message":str(exc),"type":"invalid_request_error"}})
            except Exception as exc:
                print("[StratagemNative] inference failed: "+type(exc).__name__)
                self._json(500, {"error":{"message":"Native inference failed","type":"server_error"}})
        def _reply_with_tools(self, payload: dict[str, Any], tools: list[Any], stream: bool,
                              completion_id: str, created: int, sampling: Sampling = SERVER_DEFAULTS) -> None:
            def openai_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
                return [{"index": i, "id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                        for i, c in enumerate(calls)]
            options = {"max_tokens": payload.get("max_tokens", 128), "sampling": sampling}
            if not stream:
                with model_lock:
                    reply = generate_reply(model, tokenizer, payload.get("messages"), tools, **options)
                message: dict[str, Any] = {"role": "assistant", "content": reply["content"]}
                if reply["tool_calls"]:
                    message["tool_calls"] = openai_calls(reply["tool_calls"])
                self._json(200, {
                    "id": completion_id, "object": "chat.completion", "created": created, "model": MODEL_ID,
                    "choices": [{"index": 0, "message": message,
                                 "finish_reason": "tool_calls" if reply["tool_calls"] else "stop"}],
                    "usage": {"prompt_tokens": reply["prompt_tokens"], "completion_tokens": reply["completion_tokens"],
                              "total_tokens": reply["prompt_tokens"] + reply["completion_tokens"]}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            def send(delta: dict[str, Any], finish: str | None = None) -> None:
                chunk = {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            send({"role": "assistant"})
            try:
                with model_lock:
                    reply = generate_reply(model, tokenizer, payload.get("messages"), tools,
                                           on_token=lambda text: send({"content": text}), **options)
                if reply["tool_calls"]:
                    send({"tool_calls": openai_calls(reply["tool_calls"])})
                send({}, "tool_calls" if reply["tool_calls"] else "stop")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception as exc:
                print("[StratagemNative] streaming inference failed: " + type(exc).__name__)
    return Handler

def load_vision(choice: str | None, checkpoint: str | Path, device: Any,
                lm_checkpoint: str | None = None) -> tuple[tuple[Any, Any] | None, str]:
    """(picture model or None, a line saying which one and why).

    ``choice`` is a picture model folder, or ``auto``: the picture reader the
    training sessions say is best right now, looked up in the folder that
    holds ``checkpoint`` (see vision_plan.choose_for_app). With ``auto`` a
    missing or broken picture model only turns pictures off; a folder named
    by hand that can't be loaded is an error.
    """
    if not choice:
        return None, "Pictures: off"
    from .describe import load_vlm
    if choice == "auto":
        from .vision_plan import choose_for_app
        folder, why = choose_for_app(Path(checkpoint).resolve().parent)
        if folder is None:
            return None, f"Pictures: off ({why})"
        try:
            return load_vlm(folder, device), f"Pictures: on, {why} ({folder})"
        except Exception as exc:  # a picture model must never stop the chat server
            return None, f"Pictures: off (could not load {folder}: {type(exc).__name__}: {str(exc)[:160]})"
    return load_vlm(choice, device, lm_checkpoint), f"Pictures: on ({choice})"

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default=os.environ.get("STRATAGEM_HOST","127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("STRATAGEM_PORT","11436")))
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--precision", default=os.environ.get("STRATAGEM_PRECISION", "auto"),
                        choices=["auto", *PRECISIONS],
                        help="auto (half precision on a GPU, full on the CPU), float32, bfloat16 or float16")
    parser.add_argument("--vision-checkpoint", help="Folder from stratagem-vision-train, to answer about pictures, "
                        "or 'auto' for the best picture reader in the same checkpoints folder")
    parser.add_argument("--vision-lm-checkpoint", help="Text model that vision checkpoint was trained with, if it moved")
    parser.add_argument("--share-port", type=int, default=int(os.environ.get("STRATAGEM_SHARE_PORT", "0")),
                        help="Also open this port for other apps (roleplay front ends, sites). Needs "
                             "STRATAGEM_SHARE_KEY. 0 (the default) keeps it closed. See docs/SHARING.md")
    parser.add_argument("--share-host", default=os.environ.get("STRATAGEM_SHARE_HOST", "127.0.0.1"),
                        help="Address the share port listens on (127.0.0.1 = this PC only)")
    parser.add_argument("--cors-origins", default=os.environ.get("STRATAGEM_CORS_ORIGINS", "*"),
                        help="Browser sites allowed to call the share port: * or a comma-separated list")
    parser.add_argument("--share-lan-only", action="store_true",
                        default=os.environ.get("STRATAGEM_SHARE_LAN_ONLY", "0").strip().lower() in {"1", "on", "true", "yes"},
                        help="Answer the share port only from this computer and home-network addresses")
    parser.add_argument("--quantize", default=os.environ.get("STRATAGEM_QUANTIZE", "auto"), choices=QUANTIZE_MODES,
                        help="auto (a checked 8-bit copy when answering on the CPU), int8, or off")
    parser.add_argument("--threads", default=os.environ.get("STRATAGEM_THREADS", "auto"),
                        help="Processor threads for answering on the CPU: auto (time a few counts at start-up "
                             "and keep the fastest) or a number. Not used on a GPU")
    parser.add_argument("--no-chat-priority", action="store_true",
                        default=os.environ.get("STRATAGEM_CHAT_PRIORITY", "1").strip().lower() in {"0", "off", "false", "no"},
                        help="don't ask training sessions on this PC to wait while answering")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    api_key = os.environ.get("STRATAGEM_API_KEY","")
    if args.host not in LOOPBACK and not api_key:
        parser.error("STRATAGEM_API_KEY is required when binding beyond loopback")
    try:
        parse_threads(args.threads)
    except ValueError as exc:
        parser.error(f"--threads: {exc}")
    share = None
    if args.share_port:
        if not 1 <= args.share_port <= 65535 or args.share_port == args.port:
            parser.error("--share-port must be between 1 and 65535 and differ from --port")
        try:
            share = ShareOptions(os.environ.get("STRATAGEM_SHARE_KEY", ""), parse_origins(args.cors_origins),
                                 lan_only=args.share_lan_only)
        except ValueError as exc:
            parser.error(f"STRATAGEM_SHARE_KEY: {exc}")
    model, tokenizer, device = load_model(args.checkpoint, args.device, args.precision)
    # Threads first, so the 8-bit check below times both copies fairly.
    threads = choose_threads(model, args.threads)
    model, weights = for_answering(model, tokenizer, args.quantize)
    if is_int8(model) and parse_threads(args.threads) is None:
        threads = choose_threads(model, args.threads)  # the 8-bit copy may like a different count
    print(weights["note"])
    print(threads["note"])
    print(f"Model ready on {describe_device(model)}; warm-up took {warm_up(model):.2f}s")
    try:
        vision, pictures = load_vision(args.vision_checkpoint, args.checkpoint, device, args.vision_lm_checkpoint)
    except (OSError, ValueError) as exc:
        parser.error(f"--vision-checkpoint: {exc}")
    print(pictures)
    # One answer at a time, whichever address asked. While answering, training
    # sessions on the same GPU wait (see chat_priority) so the answer stays quick.
    chat_signal = ChatSignal(enabled=not args.no_chat_priority)
    model_lock = AnsweringLock(chat_signal)
    if chat_signal.enabled:
        print(f"Training on this PC waits while Stratagem answers (signal: {chat_signal.path})")
    server = ThreadingHTTPServer((args.host,args.port),make_handler(model,tokenizer,model_lock,api_key,vision))
    print(f"Stratagem native inference ready at http://{args.host}:{args.port} on {describe_device(model)}")
    print("API: POST /v1/chat/completions; model id: "+MODEL_ID)
    if share is not None:
        shared = ThreadingHTTPServer((args.share_host, args.share_port),
                                     make_handler(model, tokenizer, model_lock, "", vision, share))
        shared.daemon_threads = True
        threading.Thread(target=shared.serve_forever, daemon=True).start()
        where = "this PC only" if args.share_host in LOOPBACK else f"address {args.share_host}"
        if share.lan_only and args.share_host not in LOOPBACK:
            where += ", home-network devices only"
        print(f"Sharing with other apps at http://{args.share_host}:{args.share_port}/v1 ({where}; key required)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Stratagem native inference.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()

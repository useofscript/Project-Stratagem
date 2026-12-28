"""Train and save a Stratagem byte-level BPE tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bpe_tokenizer import ByteBPETokenizer
from .stratagem_bpe import StratagemBPE

WINDOW_BYTES = 1024 * 1024


def sample_windows(paths: list[str], sample_mb: float, window_bytes: int = WINDOW_BYTES):
    """Yield about ``sample_mb`` of text as evenly spaced windows across the files.

    Each window starts after a newline and ends at one, so no UTF-8 character
    or line is cut. Spreading the windows covers books and code alike without
    reading gigabytes into memory.
    """
    files = [Path(p) for p in paths]
    sizes = [f.stat().st_size for f in files]
    total = sum(sizes)
    budget = int(sample_mb * 1024 * 1024)
    if total <= budget:
        for path in files:
            yield path.read_text(encoding="utf-8", errors="replace")
        return
    for path, size in zip(files, sizes):
        share = budget * size // total
        count = max(1, share // window_bytes)
        step = max(window_bytes, size // count)
        with path.open("rb") as stream:
            for index in range(count):
                stream.seek(min(index * step, max(0, size - window_bytes)))
                raw = stream.read(window_bytes)
                if index:
                    first = raw.find(b"\n")
                    raw = raw[first + 1:] if first >= 0 else raw
                last = raw.rfind(b"\n")
                raw = raw[: last + 1] if last >= 0 else raw
                yield raw.decode("utf-8", errors="replace")


def read_sft_jsonl(paths: list[str]) -> str:
    conversations: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
                messages = record.get("messages") if isinstance(record, dict) else None
                if not isinstance(messages, list):
                    raise ValueError(f"{path}:{line_number}: expected a messages array")
                for message in messages:
                    if not isinstance(message, dict):
                        raise ValueError(f"{path}:{line_number}: message must be an object")
                    role, content = message.get("role"), message.get("content")
                    if role not in {"system", "user", "assistant", "tool"}:
                        raise ValueError(f"{path}:{line_number}: unsupported message role {role!r}")
                    if role == "assistant" and "tool_calls" in message:
                        calls = message["tool_calls"]
                        if not isinstance(calls, list) or not calls:
                            raise ValueError(f"{path}:{line_number}: assistant tool_calls must be a non-empty array")
                        body = json.dumps({"tool_calls": calls}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                        conversations.append(f"\n<assistant_tool_call>\n{body}\n")
                        if isinstance(content, str) and content.strip():
                            conversations.append(content + "\n")
                    elif isinstance(content, str) and content.strip():
                        if "tool_calls" in message:
                            raise ValueError(f"{path}:{line_number}: tool_calls are only valid on assistant messages")
                        conversations.append(f"\n<{role}>\n{content}\n")
                    else:
                        raise ValueError(f"{path}:{line_number}: message content must be non-empty text")
    return "\n".join(conversations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="corpus file; repeat to combine files")
    parser.add_argument("--format", choices=("text", "sft-jsonl"), default="text")
    parser.add_argument("--out", required=True, help="output tokenizer JSON path")
    parser.add_argument("--merges", type=int, default=2000, help="older byte-BPE only (without --vocab-size)")
    parser.add_argument(
        "--vocab-size", type=int,
        help="train Stratagem's fast word splitter with this many ids in total (for example 16384)",
    )
    parser.add_argument("--sample-mb", type=float, default=256.0,
                        help="with --vocab-size: megabytes of text, spread across the corpus, to learn from")
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if args.merges < 0 or args.min_frequency < 2:
        parser.error("--merges must be non-negative and --min-frequency at least 2")
    if args.vocab_size is not None:
        if args.format != "text":
            parser.error("--vocab-size works with --format text")
        try:
            counts = StratagemBPE.count_pieces(sample_windows(args.input, args.sample_mb))
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        print(f"Counted {len(counts):,} different pieces in the sample", flush=True)
        try:
            splitter = StratagemBPE.train_from_counts(
                counts, args.vocab_size, min_frequency=args.min_frequency,
                progress=lambda done, total: print(f"learned {done}/{total} merges", flush=True),
            )
        except ValueError as exc:
            parser.error(str(exc))
        splitter.metadata = {"sample_mb": args.sample_mb, "inputs": [Path(p).name for p in args.input]}
        splitter.save(args.out)
        print(f"Saved {splitter.vocab_size}-token Stratagem word splitter to {args.out}")
        return
    try:
        if args.format == "sft-jsonl":
            corpus = read_sft_jsonl(args.input)
        else:
            corpus = "\n".join(Path(path).read_text(encoding="utf-8") for path in args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    tokenizer = ByteBPETokenizer.train(
        corpus, num_merges=args.merges, min_frequency=args.min_frequency
    )
    tokenizer.save(args.out)
    print(f"Saved {tokenizer.vocab_size}-token Stratagem BPE vocabulary to {args.out}")


if __name__ == "__main__":
    main()

"""Train and save a Stratagem byte-level BPE tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bpe_tokenizer import ByteBPETokenizer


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
                        conversations.append(f"\\n<assistant_tool_call>\\n{body}\\n")
                        if isinstance(content, str) and content.strip():
                            conversations.append(content + "\\n")
                    elif isinstance(content, str) and content.strip():
                        if "tool_calls" in message:
                            raise ValueError(f"{path}:{line_number}: tool_calls are only valid on assistant messages")
                        conversations.append(f"\\n<{role}>\\n{content}\\n")
                    else:
                        raise ValueError(f"{path}:{line_number}: message content must be non-empty text")
    return "\\n".join(conversations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="corpus file; repeat to combine files")
    parser.add_argument("--format", choices=("text", "sft-jsonl"), default="text")
    parser.add_argument("--out", required=True, help="output tokenizer JSON path")
    parser.add_argument("--merges", type=int, default=2000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if args.merges < 0 or args.min_frequency < 2:
        parser.error("--merges must be non-negative and --min-frequency at least 2")
    try:
        if args.format == "sft-jsonl":
            corpus = read_sft_jsonl(args.input)
        else:
            corpus = "\\n".join(Path(path).read_text(encoding="utf-8") for path in args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    tokenizer = ByteBPETokenizer.train(
        corpus, num_merges=args.merges, min_frequency=args.min_frequency
    )
    tokenizer.save(args.out)
    print(f"Saved {tokenizer.vocab_size}-token Stratagem BPE vocabulary to {args.out}")


if __name__ == "__main__":
    main()

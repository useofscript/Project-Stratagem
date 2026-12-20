"""Train and save a Stratagem byte-level BPE tokenizer."""
from __future__ import annotations

import argparse
from pathlib import Path

from .bpe_tokenizer import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="UTF-8 corpus file; repeat to combine files")
    parser.add_argument("--out", required=True, help="output tokenizer JSON path")
    parser.add_argument("--merges", type=int, default=2000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    if args.merges < 0 or args.min_frequency < 2:
        parser.error("--merges must be non-negative and --min-frequency at least 2")
    try:
        corpus = "\n".join(Path(path).read_text(encoding="utf-8") for path in args.input)
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    tokenizer = ByteBPETokenizer.train(
        corpus, num_merges=args.merges, min_frequency=args.min_frequency
    )
    tokenizer.save(args.out)
    print(f"Saved {tokenizer.vocab_size}-token Stratagem BPE vocabulary to {args.out}")


if __name__ == "__main__":
    main()

"""Generate text from a saved Stratagem checkpoint."""

import argparse
from pathlib import Path

import torch

from .config import ModelConfig
from .model import StratagemLM
from .file_input import FileInputError, read_file_path
from .tokenizer_loader import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Directory containing model.pt and tokenizer.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--file", action="append", default=[], metavar="PATH",
                        help="Text, code or PDF file to put before the prompt (repeatable)")
    args = parser.parse_args()
    if args.tokens < 0:
        parser.error("--tokens cannot be negative")
    attachments = []
    for path in args.file:
        try:
            attachment = read_file_path(path)
        except (OSError, FileInputError) as exc:
            parser.error(f"{path}: {exc}")
        if attachment.kind == "image":
            parser.error(f"{path}: this checkpoint can't see images yet")
        attachments.append(attachment)

    def build_prompt(file_chars=None):
        blocks = [(a if file_chars is None else a.excerpt(args.prompt, file_chars)).as_prompt_text() for a in attachments]
        return "\n".join(blocks + ([args.prompt] if args.prompt else []))

    directory = Path(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig.load(directory / "config.json")
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        parser.error("checkpoint tokenizer vocabulary does not match model configuration")
    checkpoint = torch.load(directory / "model.pt", map_location=device, weights_only=True)
    model = StratagemLM(config).to(device)
    model.load_state_dict(checkpoint["model"])
    prompt_ids = tokenizer.encode(build_prompt(), add_bos=True) or [tokenizer.bos_id]
    budget = config.context_length // max(1, len(attachments))
    while attachments and len(prompt_ids) > config.context_length and budget > 64:
        # Keep the parts of each file that best match the question.
        prompt_ids = tokenizer.encode(build_prompt(budget), add_bos=True)
        budget -= max(16, (len(prompt_ids) - config.context_length) // len(attachments))
    if len(prompt_ids) > config.context_length:
        print(f"[note] the prompt is {len(prompt_ids)} tokens but this model reads {config.context_length}; "
              "only the end is used.")
        prompt_ids = prompt_ids[-config.context_length:]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, args.tokens, args.temperature)[0].tolist()
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()

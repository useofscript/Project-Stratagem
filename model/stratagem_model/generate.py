"""Generate text from a saved Stratagem checkpoint."""

import argparse
from pathlib import Path

import torch

from .config import ModelConfig
from .model import StratagemLM
from .tokenizer_loader import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Directory containing model.pt and tokenizer.json")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if args.tokens < 0:
        parser.error("--tokens cannot be negative")

    directory = Path(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig.load(directory / "config.json")
    tokenizer = load_tokenizer(directory / "tokenizer.json")\n    if tokenizer.vocab_size != config.vocab_size:\n        parser.error("checkpoint tokenizer vocabulary does not match model configuration")
    checkpoint = torch.load(directory / "model.pt", map_location=device, weights_only=True)
    model = StratagemLM(config).to(device)
    model.load_state_dict(checkpoint["model"])
    prompt_ids = tokenizer.encode(args.prompt, add_bos=True) or [tokenizer.bos_id]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, args.tokens, args.temperature)[0].tolist()
    print(tokenizer.decode(output))


if __name__ == "__main__":
    main()

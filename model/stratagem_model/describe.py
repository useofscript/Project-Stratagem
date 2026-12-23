"""Ask a trained Stratagem vision checkpoint what is in a picture."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .file_input import image_format
from .model import StratagemLM
from .tokenizer import ByteTokenizer
from .vision import StratagemVLM, VisionConfig, pixels_from_uint8
from .vision_data import PROMPTS, encode_image_example, load_image
from .vision_train import WEIGHTS_FILE, load_language_model


def load_vlm(folder: str | Path, device: torch.device, lm_checkpoint: str | Path | None = None
             ) -> tuple[StratagemVLM, Any]:
    """Load a vision checkpoint and the text model it was trained against."""
    folder = Path(folder)
    config = VisionConfig.load(folder / "vision_config.json")
    state = torch.load(folder / WEIGHTS_FILE, map_location=device, weights_only=True)
    meta = state.get("meta", {})
    if "language_model" in state:
        lm = StratagemLM(ModelConfig(**state["language_model_config"])).to(device)
        lm.load_state_dict(state["language_model"])
        tokenizer = ByteTokenizer()
    else:
        source = lm_checkpoint or meta.get("lm_checkpoint")
        if not source:
            raise ValueError("this vision checkpoint needs --lm-checkpoint (the text model it was trained with)")
        lm, tokenizer, digest = load_language_model(Path(source), device)
        if digest != meta.get("lm_sha256"):
            raise ValueError("the text model changed since this vision checkpoint was trained; "
                             "point --lm-checkpoint at the exact model it was trained with")
    vlm = StratagemVLM(lm, config, freeze_language_model=True).to(device)
    vlm.load_vision_state_dict(state)
    vlm.eval()
    return vlm, tokenizer


def describe_picture(vlm: StratagemVLM, tokenizer: Any, picture: torch.Tensor, *, prompt: str = PROMPTS[0],
                     max_tokens: int = 96, temperature: float = 0.0) -> str:
    """``picture`` is uint8 [3, size, size]."""
    device = next(vlm.parameters()).device
    ids, mask, _ = encode_image_example(tokenizer, None, vlm.config.num_patches,
                                        vlm.language_model.config.context_length, prompt=prompt)
    new = vlm.describe(ids[None].to(device), mask[None].to(device), pixels_from_uint8(picture[None]).to(device),
                       max_new_tokens=max_tokens, temperature=temperature, eos_id=tokenizer.eos_id)
    return tokenizer.decode(new)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Folder written by stratagem-vision-train")
    parser.add_argument("--lm-checkpoint", help="Text model folder, if it moved since training")
    parser.add_argument("--prompt", default=PROMPTS[0])
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("images", nargs="+")
    args = parser.parse_args(argv)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        vlm, tokenizer = load_vlm(args.checkpoint, device, args.lm_checkpoint)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    for path in args.images:
        data = Path(path).read_bytes()
        if not image_format(data):
            print(f"{path}: not a PNG, JPEG, GIF, BMP or WebP picture")
            continue
        text = describe_picture(vlm, tokenizer, load_image(data, vlm.config.image_size), prompt=args.prompt,
                                max_tokens=args.tokens, temperature=args.temperature)

        print(f"{Path(path).name}: {text}")



if __name__ == "__main__":
    main()

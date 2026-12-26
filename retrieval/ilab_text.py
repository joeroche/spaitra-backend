import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from transformers import AutoTokenizer, CLIPTextModelWithProjection, SiglipTextModel

from retrieval.text import DESCRIPTIONS


def extract_text(model_id: str, out_path: Path, tag: str, device: str) -> None:
    names = sorted(DESCRIPTIONS)
    texts = [f"a photo of {DESCRIPTIONS[n]}." for n in names]
    tokenizer = cast(Callable[..., Any], AutoTokenizer.from_pretrained)(model_id)
    if "siglip" in model_id.lower():
        model = SiglipTextModel.from_pretrained(model_id).eval().to(device)
        inputs = tokenizer(
            texts, padding="max_length", max_length=64, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            vec = (
                model(input_ids=inputs["input_ids"]).pooler_output.float().cpu().numpy()
            )
    else:
        model = CLIPTextModelWithProjection.from_pretrained(model_id).eval().to(device)
        inputs = tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        with torch.inference_mode():
            vec = model(**inputs).text_embeds.float().cpu().numpy()
    np.save(out_path / f"{tag}_text.npy", np.asarray(vec, dtype=np.float32))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extract_text(args.model, args.out, args.tag, args.device)


if __name__ == "__main__":
    main()

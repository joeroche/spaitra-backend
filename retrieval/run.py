import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel

from retrieval.protocol import DIGEST, Matrix, cohort, cosine, evaluate

DINO = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def encode(paths: list[Path], device: str) -> tuple[Matrix, list[float]]:
    model = AutoModel.from_pretrained(DINO, revision=REVISION).eval().to(device)
    output = []
    times = []
    with torch.inference_mode():
        for path in [paths[0], *paths]:
            start = time.perf_counter()
            with Image.open(path) as img:
                rgb = (
                    ImageOps.exif_transpose(img)
                    .convert("RGB")
                    .resize((224, 224), Image.Resampling.BICUBIC)
                )
            pixels = (np.asarray(rgb) / 255.0 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            tensor = torch.tensor(pixels, dtype=torch.float32, device=device).permute(
                2, 0, 1
            )
            output.append(
                model(pixel_values=tensor[None]).last_hidden_state[0].cpu().numpy()
            )
            times.append(1000 * (time.perf_counter() - start))
    return np.asarray(output[1:], dtype=float), times[1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    paths, labels = cohort(args.root)
    tokens, elapsed = encode(paths, args.device)
    result = evaluate(cosine(tokens[:, 0]), labels, len(paths))
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "tokens.npy", tokens)
    result.update(
        manifest=DIGEST,
        model=REVISION,
        device=args.device,
        encode_ms=np.percentile(elapsed, [50, 95]).tolist(),
        maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (args.output / "baseline.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()

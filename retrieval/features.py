import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, SiglipVisionModel

from retrieval.protocol import Matrix
from retrieval.run import DINO, REVISION

SIGLIP = "google/siglip2-base-patch16-224"
SIG_REV = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
SCALES = (1.0, 0.5, 0.3, 0.2, 0.125, 0.08)


def views(path: Path, scales: tuple[float, ...]) -> Matrix:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    crops = []
    for scale in scales:
        box = (
            round(w * (1 - scale) / 2),
            round(h * (1 - scale) / 2),
            round(w * (1 + scale) / 2),
            round(h * (1 + scale) / 2),
        )
        crops.append(
            np.asarray(rgb.resize((224, 224), Image.Resampling.BICUBIC, box=box))
        )
    return np.asarray(np.asarray(crops) / 255, dtype=float)


def extract(
    paths: list[Path], device: str, siglip: bool, scales: tuple[float, ...] = SCALES
) -> tuple[Matrix, list[float]]:
    model = (
        (
            SiglipVisionModel.from_pretrained(SIGLIP, revision=SIG_REV)
            if siglip
            else AutoModel.from_pretrained(DINO, revision=REVISION)
        )
        .eval()
        .to(device)
    )
    output = []
    times = []
    with torch.inference_mode():
        for path in [paths[0], *paths]:
            start = time.perf_counter()
            rgb = views(path, scales)
            pixels = (
                (rgb - 0.5) / 0.5
                if siglip
                else (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            )
            tensor = torch.tensor(pixels, dtype=torch.float32, device=device).permute(
                0, 3, 1, 2
            )
            result = model(pixel_values=tensor)
            features = (
                result.pooler_output if siglip else result.last_hidden_state[:, 0]
            )
            output.append(features.cpu().numpy())
            times.append(1000 * (time.perf_counter() - start))
    return np.asarray(output[1:], dtype=float), times[1:]


def shifted(path: Path) -> Matrix:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    crops = []
    for scale in (0.4, 0.25, 0.15):
        for dx, dy in [(0, 0), (-0.08, 0), (0.08, 0), (0, 0.08), (0, -0.08)]:
            box = (
                round(w * ((1 - scale) / 2 + dx)),
                round(h * ((1 - scale) / 2 + dy)),
                round(w * ((1 + scale) / 2 + dx)),
                round(h * ((1 + scale) / 2 + dy)),
            )
            crops.append(
                np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR, box=box))
            )
    return np.asarray(np.asarray(crops) / 127.5 - 1, dtype=float)


def local_features(paths: list[Path], device: str) -> tuple[Matrix, list[float]]:
    model = (
        SiglipVisionModel.from_pretrained(SIGLIP, revision=SIG_REV).eval().to(device)
    )
    output = []
    times = []
    with torch.inference_mode():
        for path in [paths[0], *paths]:
            start = time.perf_counter()
            tensor = torch.tensor(
                shifted(path), dtype=torch.float32, device=device
            ).permute(0, 3, 1, 2)
            output.append(model(pixel_values=tensor).pooler_output.cpu().numpy())
            times.append(1000 * (time.perf_counter() - start))
    return np.asarray(output[1:], dtype=float), times[1:]

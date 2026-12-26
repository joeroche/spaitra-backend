import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel

from retrieval.features import shifted
from retrieval.protocol import Matrix, cohort
from retrieval.run import DINO, REVISION


def alternative(paths: list[Path], name: str, device: str) -> Matrix:
    if name == "dino":
        model = AutoModel.from_pretrained(DINO, revision=REVISION)
    elif name == "resnet":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()
    else:
        raise ValueError("unknown encoder")
    model.eval().to(device)
    out = []
    with torch.inference_mode():
        for path in paths:
            pixels = ((shifted(path) + 1) / 2 - [0.485, 0.456, 0.406]) / [
                0.229,
                0.224,
                0.225,
            ]
            tensor = torch.tensor(pixels, dtype=torch.float32, device=device).permute(
                0, 3, 1, 2
            )
            result = model(tensor)
            out.append(
                (result.last_hidden_state[:, 0] if name == "dino" else result)
                .cpu()
                .numpy()
            )
    return np.asarray(out, dtype=float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    paths, _ = cohort(args.root)
    for name in ("dino", "resnet"):
        np.save(
            args.directory / f"{name}_shift.npy", alternative(paths, name, args.device)
        )

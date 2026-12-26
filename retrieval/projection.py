import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from retrieval.methods import normalize
from retrieval.protocol import Matrix, cohort, cosine, evaluate
from retrieval.study import by_label, folds
from visual_memory.learning.projection_head import ProjectionHead

OBJECTIVES = ("triplet", "hard", "semi", "contrast", "soft")


def loss(vectors: Tensor, targets: Tensor, objective: str) -> Tensor:
    similarity = vectors @ vectors.T
    same = targets[:, None] == targets[None, :]
    positive = same & ~torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    if not positive.any(dim=1).all() or same.all(dim=1).any():
        raise ValueError("each anchor needs positives and negatives")
    negatives = similarity.masked_fill(same, -torch.inf)
    hardest = negatives.max(dim=1).values
    if objective == "contrast":
        logits = (similarity / 0.07).fill_diagonal_(-torch.inf)
        return -F.log_softmax(logits, dim=1)[positive].mean()
    if objective == "hard":
        weakest = similarity.masked_fill(~positive, torch.inf).min(dim=1).values
        return F.relu(0.2 + hardest - weakest).mean()
    rows, cols = positive.nonzero(as_tuple=True)
    pos = similarity[rows, cols]
    neg = hardest[rows]
    if objective == "semi":
        eligible = negatives[rows].masked_fill(
            negatives[rows] >= pos[:, None], -torch.inf
        )
        best = eligible.max(dim=1).values
        neg = torch.where(best.isfinite(), best, neg)
    elif objective == "soft":
        return F.softplus((neg - pos) / 0.07).mean()
    elif objective != "triplet":
        raise ValueError("unknown objective")
    return F.relu(0.2 + neg - pos).mean()


def train(x: Tensor, targets: Tensor, objective: str, steps: int) -> ProjectionHead:
    head = ProjectionHead(dim=x.shape[1])
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(steps):
        optimizer.zero_grad()
        value = loss(head(x), targets, objective)
        cast(Callable[[], None], value.backward)()
        optimizer.step()
    return head.eval()


def project(features: Matrix, labels: list[str], objective: str, steps: int) -> Matrix:
    x = torch.tensor(features, dtype=torch.float32)
    names = sorted(set(labels))
    targets = torch.tensor([names.index(label) for label in labels])
    scores = np.zeros((len(labels), len(labels)))
    for i in range(len(labels)):
        keep = torch.arange(len(labels)) != i
        centered = objective.startswith("center_")
        batch = F.normalize(x - x[keep].mean(0), dim=1) if centered else x
        head = train(
            batch[keep], targets[keep], objective.removeprefix("center_"), steps
        )
        with torch.inference_mode():
            vectors = head(batch)
            scores[i] = (vectors[i] @ vectors.T).numpy()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    _, labels = cohort(args.root)
    results = {}
    for name in ("sig", "dino", "resnet"):
        data = np.load(
            args.directory / ("shift.npy" if name == "sig" else f"{name}_shift.npy")
        )
        features = normalize(normalize(data[:, :10]).mean(axis=1))
        ridge, _ = folds(data, labels, np.eye(10, data.shape[2]), 10, 0.001)
        for objective in (
            "cosine",
            "ridge",
            *OBJECTIVES,
            "center_semi",
            "center_contrast",
            "center_hard",
        ):
            for steps in (
                (5, 20)
                if objective in OBJECTIVES
                else (20, 50)
                if objective.startswith("center_")
                else (0,)
            ):
                start = time.perf_counter()
                if objective == "cosine":
                    scores = cosine(features)
                elif objective == "ridge":
                    scores = by_label(ridge, labels, len(labels))
                else:
                    scores = project(features, labels, objective, steps)
                result = evaluate(scores, labels, len(labels))
                del result["traces"]
                result["seconds"] = time.perf_counter() - start
                results[f"{name}/{objective}/{steps}"] = result
                (args.directory / "projection.json").write_text(
                    json.dumps(results, indent=2)
                )


if __name__ == "__main__":
    main()

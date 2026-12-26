import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks/split_manifest.json"
DIGEST = "93639208ac4e031ba1b72fdca406f54507c9966b754e9be79be39a488c56ef42"


def cohort(root: Path, holdout: bool = False) -> tuple[list[Path], list[str]]:
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("manifest changed")
    split = json.loads(raw)["splits"]
    rows = [
        (root / name, label)
        for part in (["train", "test"] if holdout else ["train"])
        for label, groups in split.items()
        for name in groups[part]
    ]
    paths = [path for path, _ in rows]
    if len({hashlib.sha256(p.read_bytes()).digest() for p in paths}) != len(paths):
        raise ValueError("duplicate image")
    return paths, [label for _, label in rows]


def cosine(features: Matrix) -> Matrix:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("invalid features")
    unit = features / norms
    return unit @ unit.T


def evaluate(scores: Matrix, labels: list[str], gallery: int) -> dict[str, object]:
    n = len(labels)
    if scores.shape != (n, n) or not np.isfinite(scores).all() or not 1 < gallery <= n:
        raise ValueError("invalid score matrix or gallery")
    names = sorted(set(labels[:gallery]))
    queries = range(n) if gallery == n else range(gallery, n)
    traces = []
    ranks = []
    for i in queries:
        candidates = [
            (
                max(
                    float(scores[i, j])
                    for j in range(gallery)
                    if j != i and labels[j] == name
                ),
                name,
            )
            for name in names
        ]
        ranked = sorted(candidates, key=lambda x: (-x[0], x[1]))
        rank = [name for _, name in ranked].index(labels[i]) + 1
        ranks.append(rank)
        traces.append({"index": i, "rank": rank, "ranking": ranked})
    return {
        "n": len(ranks),
        "errors": sum(r > 1 for r in ranks),
        "recall": {
            str(k): sum(r <= k for r in ranks) / len(ranks) for k in (1, 3, 5, 10)
        },
        "mrr": float(np.mean(1 / np.array(ranks))),
        "traces": traces,
    }


def compare(before: list[int], after: list[int]) -> dict[str, int]:
    if not before or len(before) != len(after):
        raise ValueError("unpaired")
    return {
        "wins": sum(a > 1 and b == 1 for a, b in zip(before, after, strict=True)),
        "losses": sum(a == 1 and b > 1 for a, b in zip(before, after, strict=True)),
    }

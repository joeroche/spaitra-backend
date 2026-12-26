import argparse
import json
from pathlib import Path

import numpy as np
import torch

from retrieval.backbones import alternative
from retrieval.features import local_features
from retrieval.index import Index
from retrieval.methods import normalize
from retrieval.projection import train
from retrieval.protocol import cohort, cosine, evaluate
from retrieval.study import by_label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    paths, labels = cohort(args.root, True)
    names = sorted(set(labels[:60]))
    targets = torch.tensor([names.index(label) for label in labels[:60]])
    results = {}
    traces = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("sig", "dino", "resnet"):
        data = (
            local_features(paths, args.device)[0]
            if name == "sig"
            else alternative(paths, name, args.device)
        )
        features = normalize(normalize(data[:, :10]).mean(axis=1))
        index = Index.fit(data[:60], labels[:60], np.eye(len(names), data.shape[2]))
        ridge, _ = index.components(data[60:])
        scores = {"cosine": cosine(features), "ridge": by_label(ridge, labels, 60)}
        x = torch.tensor(features, dtype=torch.float32)
        for objective in ("triplet", "semi"):
            head = train(x[:60], targets, objective, 20)
            with torch.inference_mode():
                vectors = head(x)
                scores[objective] = (vectors @ vectors.T).numpy()
        for method, matrix in scores.items():
            key = f"{name}/{method}"
            report = evaluate(matrix, labels, 60)
            traces[key] = report.pop("traces")
            results[key] = report
        (args.output / "secondary.json").write_text(json.dumps(results, indent=2))
        (args.output / "secondary-traces.json").write_text(json.dumps(traces))


if __name__ == "__main__":
    main()

import argparse
import json
import resource
from pathlib import Path

import numpy as np

from retrieval.features import SIG_REV, extract, local_features
from retrieval.index import Index
from retrieval.methods import normalize, scale_scores, spatial
from retrieval.protocol import DIGEST, Matrix, cohort, cosine, evaluate
from retrieval.run import REVISION, encode
from retrieval.text import text_features


def folds(
    features: Matrix, labels: list[str], prompts: Matrix, count: int, penalty: float
) -> tuple[Matrix, Matrix]:
    outputs = []
    for i in range(len(labels)):
        index = Index.fit(
            np.delete(features, i, axis=0),
            labels[:i] + labels[i + 1 :],
            prompts,
            count,
            penalty,
        )
        outputs.append(index.components(features[i : i + 1]))
    return np.vstack([x[0] for x in outputs]), np.vstack([x[1] for x in outputs])


def by_label(scores: Matrix, labels: list[str], gallery: int) -> Matrix:
    names = sorted(set(labels[:gallery]))
    matrix = np.zeros((len(labels), len(labels)))
    matrix[len(labels) - len(scores) :, :gallery] = scores[
        :, [names.index(n) for n in labels[:gallery]]
    ]
    return matrix


def development(directory: Path, labels: list[str]) -> dict[str, object]:
    results: dict[str, object] = {}

    def record(name: str, matrix: Matrix) -> None:
        report = evaluate(matrix, labels, len(labels))
        del report["traces"]
        results[name] = report

    tokens = np.load(directory / "tokens.npy")
    record("global", cosine(tokens[:, 0]))
    for key, matrix in spatial(tokens).items():
        record("patch/" + key, matrix)
    views = []
    for model in ("dino", "sig"):
        features = np.load(directory / f"{model}.npz")["f"]
        views.append(normalize(features))
        for key, matrix in scale_scores(features).items():
            record(model + "/" + key, matrix)
    shifted = np.load(directory / "shift.npy").astype(float)
    prompts = np.load(directory / "text.npy")
    for name, data in zip(
        ("dino", "sig", "both"), [*views, np.concatenate(views, axis=-1)], strict=True
    ):
        for a, b in [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (1, 4),
            (0, 4),
            (1, 6),
            (2, 5),
            (0, 6),
        ]:
            for kind, pooled in [
                ("mean", data[:, a:b].mean(axis=1)),
                ("concat", data[:, a:b].reshape(len(labels), -1)),
            ]:
                kernel = cosine(pooled)
                for reg in (0.001, 0.01, 0.1, 1, 10):
                    precision = np.linalg.inv(kernel + np.eye(len(labels)) * reg)
                    names = sorted(set(labels))
                    targets = np.eye(len(names))[[names.index(x) for x in labels]]
                    prediction = (
                        targets - (precision @ targets) / np.diag(precision)[:, None]
                    )
                    record(
                        f"ridge/{name}/{a}-{b}/{kind}/{reg}",
                        by_label(prediction, labels, len(labels)),
                    )
    for count in (10, 15):
        for penalty in (0.001, 0.01, 0.1, 1):
            visual, text = folds(shifted, labels, prompts, count, penalty)
            for weight in (0, 4, 8, 12, 16, 24, 32, 50, 100):
                record(
                    f"local/{count}/{penalty}/{weight}",
                    by_label(visual + weight * text, labels, len(labels)),
                )
    record("prompt", by_label(text, labels, len(labels)))
    record("local_cosine", cosine(normalize(shifted[:, :10]).mean(axis=1)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    paths, labels = cohort(args.root)
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    tokens, times = encode(paths, args.device)
    np.save(directory / "tokens.npy", tokens)
    for name in ("dino", "sig"):
        f, t = extract(paths, args.device, name == "sig")
        np.savez(directory / f"{name}.npz", f=f, t=t)
    crops, local = local_features(paths, args.device)
    np.save(directory / "shift.npy", crops)
    np.save(directory / "text.npy", text_features(sorted(set(labels))))
    report = {
        "manifest": DIGEST,
        "models": [REVISION, SIG_REV],
        "device": args.device,
        "global_ms": times,
        "local_ms": local,
        "experiments": development(directory, labels),
        "maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (directory / "development.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

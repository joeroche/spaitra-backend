import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.features import SIG_REV, local_features
from retrieval.index import Index
from retrieval.methods import normalize
from retrieval.protocol import DIGEST, cohort, compare, cosine, evaluate
from retrieval.run import REVISION, encode
from retrieval.study import by_label
from retrieval.text import text_features


def summary(
    result: dict[str, Any], paths: list[Path], labels: list[str]
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for item in result["traces"]:
        i = item["index"]
        for key in [labels[i], *paths[i].stem.rsplit("_", 3)[1:]]:
            groups.setdefault(key, []).append(int(item["rank"] == 1))
    return {
        **{k: v for k, v in result.items() if k != "traces"},
        "groups": {k: [sum(v), len(v)] for k, v in groups.items()},
    }


def paired(before: list[int], after: list[int]) -> dict[str, object]:
    counts = compare(before, after)
    changes = (np.array(after) == 1).astype(float) - (np.array(before) == 1)
    objects = changes.reshape(10, 6).mean(axis=1)
    samples = np.random.default_rng(42).choice(objects, size=(10000, 10)).mean(axis=1)
    return {
        **counts,
        "delta": float(changes.mean()),
        "object_bootstrap_95": np.percentile(samples, [2.5, 97.5]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    paths, labels = cohort(args.root, True)
    gallery = 60
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    tokens, global_time = encode(paths, args.device)
    features, local_time = local_features(paths, args.device)
    prompts = text_features(sorted(set(labels[:gallery])))
    index = Index.fit(features[:gallery], labels[:gallery], prompts)
    visual, text = index.components(features[gallery:])
    scores = {
        "global": cosine(tokens[:, 0]),
        "local_cosine": cosine(normalize(features[:, :10]).mean(axis=1)),
    }
    for key, prediction in [
        ("prompt", text),
        ("ridge", visual),
        ("fusion", visual + 16 * text),
    ]:
        scores[key] = by_label(prediction, labels, gallery)
    results: dict[str, Any] = {
        k: evaluate(v, labels, gallery) for k, v in scores.items()
    }
    ranks = {
        k: [row["rank"] for row in result["traces"]] for k, result in results.items()
    }
    (directory / "traces.json").write_text(json.dumps(results, indent=2))
    timings = []
    for _ in range(5):
        run = []
        for feature, item in zip(
            features[gallery:], results["fusion"]["traces"], strict=True
        ):
            start = time.perf_counter_ns()
            ranked = index.rank(feature[None], 16)[0]
            run.append((time.perf_counter_ns() - start) / 1e6)
            if ranked[0][0] != item["ranking"][0][1]:
                raise RuntimeError("online/offline disagreement")
        timings.append(run)
    times = np.asarray(timings)
    report = {
        "manifest": DIGEST,
        "models": [REVISION, SIG_REV],
        "device": args.device,
        "metrics": {k: summary(v, paths, labels) for k, v in results.items()},
        "paired_vs": {
            k: paired(v, ranks["fusion"]) for k, v in ranks.items() if k != "fusion"
        },
        "p50_p95_ms": {
            "global_encode": np.percentile(global_time[gallery:], [50, 95]).tolist(),
            "local_encode": np.percentile(local_time[gallery:], [50, 95]).tolist(),
            "cached_rank": np.percentile(times, [50, 95]).tolist(),
            "encode_plus_rank": np.percentile(
                np.asarray(local_time[gallery:]) + np.median(times, axis=0), [50, 95]
            ).tolist(),
        },
        "rank_medians_ms": np.median(times, axis=1).tolist(),
        "maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "index_bytes": index.weights.nbytes + index.prompts.nbytes,
    }
    (directory / "holdout.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

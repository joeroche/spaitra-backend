import argparse
import json
from pathlib import Path

from retrieval.protocol import DIGEST, MANIFEST, compare


def verify(directory: Path, reference: Path) -> None:
    report = json.loads((directory / "holdout.json").read_text())
    expected = json.loads(reference.read_text())
    trace = json.loads((directory / "traces.json").read_text())
    manifest = json.loads(MANIFEST.read_text())
    labels = [
        label for label, group in manifest["splits"].items() for _ in group["test"]
    ]
    if (
        report["manifest"] != DIGEST
        or expected["manifest"] != DIGEST
        or report["models"] != expected["models"]
        or set(trace) != set(expected["metrics"])
    ):
        raise ValueError("incompatible runs")
    ranks = {}
    for method, data in trace.items():
        rows = data["traces"]
        if [row["index"] for row in rows] != list(range(60, 120)):
            raise ValueError("unpaired queries")
        values = []
        for label, row in zip(labels, rows, strict=True):
            ranking = row["ranking"]
            names = [name for _, name in ranking]
            if sorted(names) != sorted(manifest["labels"]) or ranking != sorted(
                ranking, key=lambda x: (-x[0], x[1])
            ):
                raise ValueError("invalid ranking")
            rank = names.index(label) + 1
            if rank != row["rank"]:
                raise ValueError("incorrect rank")
            values.append(rank)
        ranks[method] = values
        metrics = report["metrics"][method]
        for k in [1, 3, 5, 10]:
            actual = sum(r <= k for r in values) / len(values)
            if (
                actual != metrics["recall"][str(k)]
                or actual < expected["metrics"][method]["recall"][str(k)]
            ):
                raise ValueError(f"{method} recall@{k} mismatch or regression")
    for name, values in ranks.items():
        if name != "fusion":
            paired = report["paired_vs"][name]
            if compare(values, ranks["fusion"]) != {
                k: paired[k] for k in ("wins", "losses")
            }:
                raise ValueError("incorrect pair counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--reference", type=Path, default=Path("retrieval/evidence/holdout.json")
    )
    args = parser.parse_args()
    verify(args.directory, args.reference)

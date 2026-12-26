import argparse
import hashlib
import json
import resource
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    SiglipTextModel,
)

from retrieval.features import SIG_REV, SIGLIP, local_features
from retrieval.index import Index
from retrieval.methods import normalize
from retrieval.protocol import DIGEST, Matrix, cohort, compare, cosine, evaluate
from retrieval.study import by_label

VLM_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
VLM_REV = "753c1752602b5e739af7a7fa6947a635051897a3"
VLM_SIZE = 1015025832
VLM_SHA256 = "d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2"
INSTRUCTION = (
    "Identify the main personal object in this photo using a short phrase "
    "with its color, material, and distinguishing features. Ignore the background."
)
CROP_SCALE = 0.4
MAX_SIDE = 512
MAX_TOKENS = 32
DEFAULT_WEIGHT = 16.0
WEIGHT_GRID = (0.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def verify_weights(model_dir: Path) -> None:
    weights = model_dir / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size != VLM_SIZE:
        raise ValueError("incomplete local VLM weights")
    digest = hashlib.sha256()
    with weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != VLM_SHA256:
        raise ValueError("local VLM checksum mismatch")


def crop_for_vlm(path: Path, scale: float = CROP_SCALE) -> Image.Image:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = rgb.size
    box = (
        round(width * (1 - scale) / 2),
        round(height * (1 - scale) / 2),
        round(width * (1 + scale) / 2),
        round(height * (1 + scale) / 2),
    )
    cropped = rgb.crop(box)
    cropped.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.BICUBIC)
    return cropped


def clean_caption(raw: str) -> str:
    line = " ".join(raw.replace("\n", " ").split())
    return line.strip(" \"'`")


def generate_captions(
    paths: list[Path], model_dir: Path, device: str
) -> tuple[list[dict[str, object]], list[float], float]:
    verify_weights(model_dir)
    processor = cast(Any, AutoProcessor.from_pretrained)(
        str(model_dir), local_files_only=True
    )
    processor.image_processor.do_image_splitting = False
    processor.image_processor.size = {"longest_edge": MAX_SIDE}
    dtype = torch.float16 if device == "mps" else torch.float32
    model = (
        AutoModelForImageTextToText.from_pretrained(
            str(model_dir), local_files_only=True, dtype=dtype
        )
        .to(device)
        .eval()
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    records: list[dict[str, object]] = []
    timings: list[float] = []
    warmup_ms = 0.0
    with torch.inference_mode():
        for step, path in enumerate([paths[0], *paths]):
            image = crop_for_vlm(path)
            start = time.perf_counter()
            inputs = processor(text=prompt, images=[image], return_tensors="pt")
            tensor_inputs = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in inputs.items()
            }
            output_ids = model.generate(
                **tensor_inputs,
                max_new_tokens=MAX_TOKENS,
                do_sample=False,
            )
            prompt_len = int(tensor_inputs["input_ids"].shape[1])
            text = clean_caption(
                str(
                    processor.decode(
                        output_ids[0, prompt_len:], skip_special_tokens=True
                    )
                )
            )
            elapsed_ms = 1000.0 * (time.perf_counter() - start)
            if step == 0:
                warmup_ms = elapsed_ms
            else:
                records.append({"id": f"p{step - 1:02d}", "caption": text})
                timings.append(elapsed_ms)
    return records, timings, warmup_ms


def encode_captions(captions: list[str]) -> tuple[Matrix, float]:
    start = time.perf_counter()
    tokenizer = cast(Callable[..., Any], AutoTokenizer.from_pretrained)(
        SIGLIP, revision=SIG_REV
    )
    model = SiglipTextModel.from_pretrained(SIGLIP, revision=SIG_REV).eval()
    texts = [cap if cap else "unknown object" for cap in captions]
    inputs = tokenizer(
        texts,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        raw = np.asarray(
            model(input_ids=inputs.input_ids).pooler_output.numpy(), dtype=float
        )
    elapsed_ms = 1000.0 * (time.perf_counter() - start)
    vectors = normalize(raw)
    for i, cap in enumerate(captions):
        if not cap.strip():
            vectors[i] = 0.0
    return vectors, elapsed_ms


def aggregate_prompts(
    embeddings: Matrix,
    gallery_indices: list[int],
    labels: list[str],
    names: list[str],
    shift: int = 0,
) -> Matrix:
    dim = embeddings.shape[1]
    result = np.zeros((len(names), dim), dtype=float)
    for pos in range(len(names)):
        source = names[(pos + shift) % len(names)]
        rows = [
            embeddings[j]
            for j in gallery_indices
            if labels[j] == source and np.linalg.norm(embeddings[j]) > 0
        ]
        if rows:
            mean = np.mean(np.asarray(rows, dtype=float), axis=0)
            norm = float(np.linalg.norm(mean))
            if norm > 0:
                result[pos] = mean / norm
    return result


def crop_text_scores(crops: Matrix, prompts: Matrix) -> Matrix:
    unit = normalize(crops)
    return (unit @ prompts.T).max(axis=1)


def corrupt_embeddings(
    embeddings: Matrix,
    labels: list[str],
    mode: str,
    fraction: float,
    seed: int,
) -> Matrix:
    rng = np.random.default_rng(seed)
    out = embeddings.copy()
    n = len(labels)
    count = round(n * fraction)
    if count <= 0:
        return out
    chosen = rng.choice(n, size=count, replace=False)
    for idx in chosen:
        if mode == "missing":
            out[idx] = 0.0
        elif mode == "misleading":
            candidates = [j for j in range(n) if labels[j] != labels[idx]]
            replacement = int(rng.choice(candidates))
            out[idx] = embeddings[replacement]
        else:
            raise ValueError("unknown corruption mode")
    return out


def summarize_matrix(
    scores: Matrix, labels: list[str], gallery: int
) -> tuple[dict[str, object], list[int]]:
    report = evaluate(scores, labels, gallery)
    traces = cast(list[dict[str, object]], report.pop("traces"))
    ranks = [cast(int, row["rank"]) for row in traces]
    ties = sum(
        1
        for row in traces
        if len(cast(list[list[object]], row["ranking"])) > 1
        and cast(list[list[object]], row["ranking"])[0][0]
        == cast(list[list[object]], row["ranking"])[1][0]
    )
    report["top1_ties"] = ties
    return report, ranks


def evaluate_loo(
    features: Matrix,
    cap_emb: Matrix,
    labels: list[str],
    weight: float = DEFAULT_WEIGHT,
    shift: int = 0,
    paths: list[Path] | None = None,
) -> dict[str, object]:
    n = len(labels)
    names = sorted(set(labels))
    visual_rows = np.zeros((n, len(names)), dtype=float)
    text_rows = np.zeros((n, len(names)), dtype=float)
    rank_times: list[float] = []
    for i in range(n):
        gallery = [j for j in range(n) if j != i]
        prompts = aggregate_prompts(cap_emb, gallery, labels, names, shift=shift)
        gal_features = features[gallery]
        gal_labels = [labels[j] for j in gallery]
        eye = np.eye(len(names), features.shape[2])
        index = Index.fit(gal_features, gal_labels, eye, count=10, penalty=0.001)
        t0 = time.perf_counter_ns()
        vis, _ = index.components(features[i : i + 1])
        txt = crop_text_scores(features[i : i + 1], prompts)
        _ = vis + weight * txt
        rank_times.append((time.perf_counter_ns() - t0) / 1e6)
        visual_rows[i] = vis[0]
        text_rows[i] = txt[0]
    cosine_mat = cosine(normalize(features[:, :10]).mean(axis=1))
    metrics: dict[str, object] = {}
    ranks_map: dict[str, list[int]] = {}
    for key, mat in (
        ("local_cosine", cosine_mat),
        ("ridge", by_label(visual_rows, labels, n)),
        ("auto_text", by_label(text_rows, labels, n)),
        (
            f"fusion_{int(weight)}",
            by_label(visual_rows + weight * text_rows, labels, n),
        ),
    ):
        report, ranks = summarize_matrix(mat, labels, n)
        metrics[key] = report
        ranks_map[key] = ranks
    sweep: dict[str, object] = {}
    for w in WEIGHT_GRID:
        report, _ = summarize_matrix(
            by_label(visual_rows + w * text_rows, labels, n), labels, n
        )
        sweep[str(int(w))] = {
            "top1": cast(dict[str, float], report["recall"])["1"],
            "recall_3": cast(dict[str, float], report["recall"])["3"],
            "mrr": report["mrr"],
            "errors": report["errors"],
        }
    paired = {
        "fusion_vs_ridge": compare(
            ranks_map["ridge"], ranks_map[f"fusion_{int(weight)}"]
        ),
        "fusion_vs_text": compare(
            ranks_map["auto_text"], ranks_map[f"fusion_{int(weight)}"]
        ),
        "text_vs_ridge": compare(ranks_map["ridge"], ranks_map["auto_text"]),
    }
    output: dict[str, object] = {
        "metrics": metrics,
        "paired": paired,
        "weight_sweep": sweep,
        "rank_p50_p95_ms": np.percentile(rank_times, [50, 95]).tolist(),
    }
    if paths is not None:
        groups: dict[str, list[int]] = {}
        fusion_ranks = ranks_map[f"fusion_{int(weight)}"]
        ridge_ranks = ranks_map["ridge"]
        text_ranks = ranks_map["auto_text"]
        for i, path in enumerate(paths):
            for tag in (labels[i], *path.stem.rsplit("_", 3)[1:]):
                groups.setdefault(tag, []).append(i)
        output["groups"] = {
            tag: {
                "n": len(idxs),
                "ridge_top1": sum(ridge_ranks[i] == 1 for i in idxs),
                "auto_text_top1": sum(text_ranks[i] == 1 for i in idxs),
                "fusion_top1": sum(fusion_ranks[i] == 1 for i in idxs),
            }
            for tag, idxs in sorted(groups.items())
        }
    return output


def evaluate_one_shot(
    features: Matrix,
    cap_emb: Matrix,
    labels: list[str],
    weight: float = DEFAULT_WEIGHT,
    shift: int = 0,
) -> dict[str, object]:
    names = sorted(set(labels))
    by_name = {
        name: [i for i, label in enumerate(labels) if label == name] for name in names
    }
    slots = min(len(v) for v in by_name.values())
    totals: dict[str, list[int]] = {
        "local_cosine": [],
        "ridge": [],
        "auto_text": [],
        f"fusion_{int(weight)}": [],
    }
    for slot in range(slots):
        gallery = [by_name[name][slot] for name in names]
        queries = [i for i in range(len(labels)) if i not in gallery]
        order = [*gallery, *queries]
        reordered_labels = [labels[i] for i in order]
        reordered_feat = features[order]
        gal_count = len(gallery)
        prompts = aggregate_prompts(cap_emb, gallery, labels, names, shift=shift)
        eye = np.eye(len(names), features.shape[2])
        index = Index.fit(
            reordered_feat[:gal_count],
            reordered_labels[:gal_count],
            eye,
            count=10,
            penalty=0.001,
        )
        visual, _ = index.components(reordered_feat[gal_count:])
        text = crop_text_scores(reordered_feat[gal_count:], prompts)
        mats = {
            "local_cosine": cosine(normalize(reordered_feat[:, :10]).mean(axis=1)),
            "ridge": by_label(visual, reordered_labels, gal_count),
            "auto_text": by_label(text, reordered_labels, gal_count),
            f"fusion_{int(weight)}": by_label(
                visual + weight * text, reordered_labels, gal_count
            ),
        }
        for key, mat in mats.items():
            _, ranks = summarize_matrix(mat, reordered_labels, gal_count)
            totals[key].extend(ranks)
    metrics = {
        key: {
            "n": len(ranks),
            "errors": sum(r > 1 for r in ranks),
            "recall": {
                str(k): sum(r <= k for r in ranks) / len(ranks) for k in (1, 3, 5, 10)
            },
            "mrr": float(np.mean(1 / np.array(ranks))),
        }
        for key, ranks in totals.items()
    }
    fkey = f"fusion_{int(weight)}"
    return {
        "trials": slots,
        "queries_per_trial": len(labels) - len(names),
        "metrics": metrics,
        "paired": {
            "fusion_vs_ridge": compare(totals["ridge"], totals[fkey]),
            "fusion_vs_text": compare(totals["auto_text"], totals[fkey]),
            "text_vs_ridge": compare(totals["ridge"], totals["auto_text"]),
        },
    }


def caption_stats(
    records: Sequence[Mapping[str, object]], labels: list[str]
) -> dict[str, object]:
    captions = [str(row["caption"]).strip() for row in records]
    normalized = [cap.lower() for cap in captions]
    empty = sum(not cap for cap in normalized)
    unique_total = len({cap for cap in normalized if cap})
    by_cap: dict[str, set[str]] = {}
    for cap, label in zip(normalized, labels, strict=True):
        if cap:
            by_cap.setdefault(cap, set()).add(label)
    cross_label_dupes = sum(1 for group in by_cap.values() if len(group) > 1)
    word_counts = [len(cap.split()) for cap in normalized if cap]
    return {
        "count": len(captions),
        "empty": empty,
        "unique_nonempty": unique_total,
        "cross_label_duplicate_phrases": cross_label_dupes,
        "words_p50_p95_max": (
            [
                float(np.percentile(word_counts, 50)),
                float(np.percentile(word_counts, 95)),
                int(max(word_counts)),
            ]
            if word_counts
            else [0.0, 0.0, 0]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("evidence_path", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--reuse-captions", action="store_true")
    parser.add_argument("--features-path", type=Path, default=None)
    args = parser.parse_args()
    paths, labels = cohort(args.root)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    cap_file = args.audit_dir / "captions.json"
    if args.reuse_captions and cap_file.is_file():
        payload = json.loads(cap_file.read_text())
        records = cast(list[dict[str, object]], payload["records"])
        cap_ms = cast(list[float], payload["caption_ms"])
        warmup_ms = float(payload["warmup_ms"])
    else:
        records, cap_ms, warmup_ms = generate_captions(
            paths, args.model_dir, args.device
        )
        cap_file.write_text(
            json.dumps(
                {
                    "model_id": VLM_ID,
                    "model_revision": VLM_REV,
                    "instruction": INSTRUCTION,
                    "crop_scale": CROP_SCALE,
                    "max_side": MAX_SIDE,
                    "max_tokens": MAX_TOKENS,
                    "warmup_ms": warmup_ms,
                    "caption_ms": cap_ms,
                    "records": records,
                },
                indent=2,
            )
        )
    captions = [str(row["caption"]) for row in records]
    cap_emb, text_encode_ms = encode_captions(captions)
    np.save(args.audit_dir / "caption_emb.npy", cap_emb)
    if args.features_path is not None and args.features_path.is_file():
        features = np.load(args.features_path).astype(float)
        local_ms: list[float] | None = None
    else:
        features, local_ms = local_features(paths, args.device)
        np.save(args.audit_dir / "shift_dev.npy", features)
    primary_loo = evaluate_loo(features, cap_emb, labels, DEFAULT_WEIGHT, paths=paths)
    permuted_loo = evaluate_loo(features, cap_emb, labels, DEFAULT_WEIGHT, shift=1)
    one_shot = evaluate_one_shot(features, cap_emb, labels, DEFAULT_WEIGHT)
    one_shot_perm = evaluate_one_shot(
        features, cap_emb, labels, DEFAULT_WEIGHT, shift=1
    )
    ablations: dict[str, object] = {}
    for mode in ("missing", "misleading"):
        for frac in (0.2, 0.5):
            corrupted = corrupt_embeddings(cap_emb, labels, mode, frac, seed=42)
            res = evaluate_loo(features, corrupted, labels, DEFAULT_WEIGHT)
            ablations[f"{mode}_{int(frac * 100)}"] = {
                "metrics": res["metrics"],
                "paired": res["paired"],
            }
    report: dict[str, object] = {
        "manifest": DIGEST,
        "split": "development_train_60_loo",
        "device": args.device,
        "models": {
            "vlm": VLM_ID,
            "vlm_revision": VLM_REV,
            "vlm_sha256": VLM_SHA256,
            "vision_text_encoder": SIGLIP,
            "vision_text_revision": SIG_REV,
        },
        "protocol": {
            "instruction": INSTRUCTION,
            "crop_scale": CROP_SCALE,
            "max_side": MAX_SIDE,
            "do_image_splitting": False,
            "dtype": "float16" if args.device == "mps" else "float32",
            "max_new_tokens": MAX_TOKENS,
            "do_sample": False,
            "ridge_count": 10,
            "ridge_penalty": 0.001,
            "fusion_weight": DEFAULT_WEIGHT,
            "label_leakage_controls": [
                "pixels_only_input",
                "opaque_ids",
                "fold_gallery_only_aggregation",
                "no_query_image_in_gallery",
            ],
        },
        "caption_stats": caption_stats(records, labels),
        "timing_ms": {
            "vlm_warmup": warmup_ms,
            "vlm_per_photo_p50_p95_mean_max": [
                float(np.percentile(cap_ms, 50)),
                float(np.percentile(cap_ms, 95)),
                float(np.mean(cap_ms)),
                float(np.max(cap_ms)),
            ],
            "text_encode_total_60": text_encode_ms,
            "image_encode_p50_p95": (
                np.percentile(local_ms, [50, 95]).tolist() if local_ms else None
            ),
            "rank_p50_p95": primary_loo["rank_p50_p95_ms"],
        },
        "loo_6_ref": primary_loo,
        "loo_permuted_control": {
            "metrics": permuted_loo["metrics"],
            "paired": permuted_loo["paired"],
        },
        "one_shot": one_shot,
        "one_shot_permuted_control": {
            "metrics": one_shot_perm["metrics"],
            "paired": one_shot_perm["paired"],
        },
        "ablations": ablations,
        "maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    args.evidence_path.parent.mkdir(parents=True, exist_ok=True)
    args.evidence_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

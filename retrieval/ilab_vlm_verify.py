import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT = (
    "Image 1 is a query photo. Image 2 is a reference photo. "
    "Do both photos show the EXACT SAME individual physical object "
    "(same specific item, ignoring background, surface, distance, angle, and lighting)? "
    "Pay close attention to exact markings, printed text, logos, colors, hardware, and shape. "
    "Answer only Yes or No."
)


def load_object_crop(
    path: Path,
    box: tuple[float, float, float, float],
    pad: float = 0.25,
    max_side: int = 512,
) -> Image.Image:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    w, h = rgb.size
    bw = max(box[2] - box[0], 0.05)
    bh = max(box[3] - box[1], 0.05)
    x0 = max(0, round((box[0] - bw * pad) * w))
    y0 = max(0, round((box[1] - bh * pad) * h))
    x1 = min(w, max(x0 + 1, round((box[2] + bw * pad) * w)))
    y1 = min(h, max(y0 + 1, round((box[3] + bh * pad) * h)))
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    scale = max_side / max(cw, ch)
    if scale < 1.0:
        crop = crop.resize(
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            Image.Resampling.BICUBIC,
        )
    return crop


def _box_from_row(row: dict[str, object]) -> tuple[float, float, float, float]:
    raw = row.get("gdino_box") or row.get("box") or [0.25, 0.25, 0.75, 0.75]
    vals = [float(x) for x in raw]  # type: ignore[attr-defined]
    return (vals[0], vals[1], vals[2], vals[3])


def score_pairs(
    model_id: str,
    image_dir: Path,
    meta: list[dict[str, object]],
    candidates: list[dict[str, object]],
    out_path: Path,
    device: str,
    pad: float,
) -> None:
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc = cast(Callable[..., Any], AutoProcessor.from_pretrained)(model_id)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
        .eval()
        .to(device)
    )
    tok = proc.tokenizer
    yes_ids = list(
        {int(tok.encode(t, add_special_tokens=False)[0]) for t in ("Yes", "yes")}
    )
    no_ids = list(
        {int(tok.encode(t, add_special_tokens=False)[0]) for t in ("No", "no")}
    )
    crops = [
        load_object_crop(image_dir / str(row["file"]), _box_from_row(row), pad=pad)
        for row in meta
    ]
    results: list[dict[str, object]] = []
    times: list[float] = []
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text_prompt = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    with torch.inference_mode():
        for entry in candidates:
            q_idx = int(cast(int, entry["query_idx"]))
            cand_list = cast(list[dict[str, object]], entry["candidates"])
            q_scores: list[dict[str, object]] = []
            t0 = time.perf_counter()
            for cand in cand_list:
                r_idx = int(cast(int, cand["ref_idx"]))
                inputs = proc(
                    text=[text_prompt],
                    images=[crops[q_idx], crops[r_idx]],
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                logits = model(**inputs).logits[0, -1].float()
                yes_logit = float(torch.logsumexp(logits[yes_ids], dim=0).item())
                no_logit = float(torch.logsumexp(logits[no_ids], dim=0).item())
                diff = yes_logit - no_logit
                q_scores.append(
                    {
                        "class_idx": int(cast(int, cand["class_idx"])),
                        "ref_idx": r_idx,
                        "yes_no_logit": diff,
                    }
                )
            times.append((time.perf_counter() - t0) * 1000.0)
            results.append({"query_idx": q_idx, "scores": q_scores})
    payload = {
        "model_id": model_id,
        "pad": pad,
        "ms_p50_per_query": float(np.median(times)),
        "ms_p95_per_query": float(np.percentile(times, 95)),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pad", type=float, default=0.35)
    args = parser.parse_args()
    meta = json.loads(args.meta.read_text())
    cands = json.loads(args.candidates.read_text())
    score_pairs(args.model, args.images, meta, cands, args.out, args.device, args.pad)


if __name__ == "__main__":
    main()

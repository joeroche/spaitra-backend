import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModel,
    CLIPVisionModelWithProjection,
    SiglipVisionModel,
)


def square_pad_box(
    box: tuple[float, float, float, float], pad_frac: float, min_frac: float
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    side = max(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_frac), min_frac)
    nx0 = max(0.0, cx - side * 0.5)
    ny0 = max(0.0, cy - side * 0.5)
    nx1 = min(1.0, nx0 + side)
    ny1 = min(1.0, ny0 + side)
    return (max(0.0, nx1 - side), max(0.0, ny1 - side), nx1, ny1)


def make_crops(
    path: Path,
    vis_box: tuple[float, float, float, float],
    gdino_box: tuple[float, float, float, float] | None,
    mask_path: Path | None,
    size: int,
    variant: str,
) -> list[Image.Image]:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    w, h = rgb.size
    mask_img: Image.Image | None = None
    if mask_path is not None and mask_path.exists():
        with Image.open(mask_path) as m:
            mask_img = m.convert("L").resize((w, h), Image.Resampling.BILINEAR)

    def crop_norm(
        box: tuple[float, float, float, float], masked: bool = False
    ) -> Image.Image:
        src = rgb
        if masked and mask_img is not None:
            bg = Image.new("RGB", (w, h), (128, 128, 128))
            src = Image.composite(rgb, bg, mask_img)
        x0 = max(0, round(box[0] * w))
        y0 = max(0, round(box[1] * h))
        x1 = min(w, max(x0 + 1, round(box[2] * w)))
        y1 = min(h, max(y0 + 1, round(box[3] * h)))
        return src.crop((x0, y0, x1, y1)).resize((size, size), Image.Resampling.BICUBIC)

    def center_box(
        scale: float, dx: float = 0.0, dy: float = 0.0
    ) -> tuple[float, float, float, float]:
        return (
            max(0.0, (1.0 - scale) * 0.5 + dx),
            max(0.0, (1.0 - scale) * 0.5 + dy),
            min(1.0, (1.0 + scale) * 0.5 + dx),
            min(1.0, (1.0 + scale) * 0.5 + dy),
        )

    if variant == "bank":
        gb = gdino_box if gdino_box is not None else vis_box
        return [
            crop_norm(center_box(0.40)),
            crop_norm(center_box(0.40, -0.08, 0.0)),
            crop_norm(center_box(0.40, 0.08, 0.0)),
            crop_norm(center_box(0.40, 0.0, 0.08)),
            crop_norm(center_box(0.40, 0.0, -0.08)),
            crop_norm(center_box(0.25)),
            crop_norm(center_box(0.25, -0.08, 0.0)),
            crop_norm(center_box(0.25, 0.08, 0.0)),
            crop_norm(center_box(0.25, 0.0, 0.08)),
            crop_norm(center_box(0.25, 0.0, -0.08)),
            crop_norm(center_box(0.15)),
            crop_norm(center_box(0.15, -0.08, 0.0)),
            crop_norm(center_box(0.15, 0.08, 0.0)),
            crop_norm(center_box(0.15, 0.0, 0.08)),
            crop_norm(center_box(0.15, 0.0, -0.08)),
            crop_norm(square_pad_box(gb, 0.15, 0.04)),
            crop_norm(square_pad_box(gb, 0.35, 0.06)),
            crop_norm(square_pad_box(gb, 0.75, 0.10)),
            crop_norm(square_pad_box(gb, 1.30, 0.14)),
            crop_norm(square_pad_box(vis_box, 0.12, 0.06), masked=True),
            crop_norm(square_pad_box(vis_box, 0.12, 0.06), masked=False),
            crop_norm(center_box(0.65)),
            crop_norm(center_box(1.0)),
        ]
    crops = []
    for scale in (0.4, 0.25, 0.15):
        for dx, dy in (
            (0.0, 0.0),
            (-0.08, 0.0),
            (0.08, 0.0),
            (0.0, 0.08),
            (0.0, -0.08),
        ):
            crops.append(crop_norm(center_box(scale, dx, dy)))
    return crops


def _to_box(raw: object) -> tuple[float, float, float, float]:
    vals = [float(x) for x in raw]  # type: ignore[attr-defined]
    return (vals[0], vals[1], vals[2], vals[3])


def extract_model(
    model_id: str,
    image_dir: Path,
    meta: list[dict[str, object]],
    out_dir: Path,
    tag: str,
    variant: str,
    device: str,
    save_patches: bool,
) -> None:
    lower = model_id.lower()
    is_siglip = "siglip" in lower
    is_clip = "clip" in lower and not is_siglip
    dtype = torch.float16 if device != "cpu" else torch.float32
    proc = cast(Callable[..., Any], AutoImageProcessor.from_pretrained)(model_id)
    if is_siglip:
        model = (
            SiglipVisionModel.from_pretrained(model_id, torch_dtype=dtype)
            .eval()
            .to(device)
        )
    elif is_clip:
        model = (
            CLIPVisionModelWithProjection.from_pretrained(model_id, torch_dtype=dtype)
            .eval()
            .to(device)
        )
    else:
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).eval().to(device)
    size_cfg = getattr(proc, "size", None) or {}
    crop_cfg = getattr(proc, "crop_size", None) or {}
    size = int(
        crop_cfg.get(
            "height",
            size_cfg.get("height", size_cfg.get("shortest_edge", 384)),
        )
    )
    feats: list[np.ndarray] = []
    patches_gd: list[np.ndarray] = []
    patches_ctr: list[np.ndarray] = []
    times: list[float] = []
    with torch.inference_mode():
        for row in meta:
            t0 = time.perf_counter()
            img_path = image_dir / str(row["file"])
            vis_box = _to_box(row.get("box", [0.25, 0.25, 0.75, 0.75]))
            gb_raw = row.get("gdino_box")
            gd_box = _to_box(gb_raw) if gb_raw is not None else None
            mp_raw = row.get("mask")
            mask_path = (image_dir / str(mp_raw)) if mp_raw else None
            crops = make_crops(img_path, vis_box, gd_box, mask_path, size, variant)
            chunks = []
            for start in range(0, len(crops), 8):
                batch = crops[start : start + 8]
                inputs = proc(images=batch, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
                res = model(pixel_values=pixel_values)
                if is_siglip:
                    chunks.append(res.pooler_output.float().cpu().numpy())
                elif is_clip:
                    chunks.append(res.image_embeds.float().cpu().numpy())
                else:
                    chunks.append(res.last_hidden_state[:, 0].float().cpu().numpy())
                    if save_patches and start == 0:
                        skip = 5 if "register" in lower else 1
                        patches_ctr.append(
                            res.last_hidden_state[0, skip:]
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float16)
                        )
                    if save_patches and variant == "bank" and start == 16:
                        skip = 5 if "register" in lower else 1
                        patches_gd.append(
                            res.last_hidden_state[0, skip:]
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float16)
                        )
            feats.append(np.concatenate(chunks, axis=0))
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(feats, dtype=np.float32)
    np.save(out_dir / f"{tag}.npy", arr)
    if save_patches and patches_ctr:
        np.save(
            out_dir / f"{tag}_patches_ctr.npy",
            np.asarray(patches_ctr, dtype=np.float16),
        )
    if save_patches and patches_gd:
        np.save(
            out_dir / f"{tag}_patches_gd.npy", np.asarray(patches_gd, dtype=np.float16)
        )
    summary = {
        "tag": tag,
        "model_id": model_id,
        "variant": variant,
        "shape": list(arr.shape),
        "size": size,
        "ms_p50": float(np.median(times)),
        "ms_p95": float(np.percentile(times, 95)),
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--variant", default="bank")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patches", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(args.meta.read_text())
    extract_model(
        args.model,
        args.images,
        meta,
        args.out,
        args.tag,
        args.variant,
        args.device,
        args.patches,
    )


if __name__ == "__main__":
    main()

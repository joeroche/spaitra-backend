from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from retrieval.protocol import Matrix


@dataclass(frozen=True)
class LocalKeypoints:
    points: np.ndarray
    descriptors: np.ndarray | None


def load_crop_gray(
    path: Path,
    box: tuple[float, float, float, float],
    max_side: int = 1024,
    pad: float = 0.08,
) -> np.ndarray:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    bw = max(box[2] - box[0], 0.05)
    bh = max(box[3] - box[1], 0.05)
    x0 = max(0, round((box[0] - bw * pad) * w))
    y0 = max(0, round((box[1] - bh * pad) * h))
    x1 = min(w, round((box[2] + bw * pad) * w))
    y1 = min(h, round((box[3] + bh * pad) * h))
    crop = rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
    cw, ch = crop.size
    scale = max_side / max(cw, ch)
    if scale < 1.0:
        crop = crop.resize(
            (max(1, round(cw * scale)), max(1, round(ch * scale))),
            Image.Resampling.BILINEAR,
        )
    arr = np.asarray(crop)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def extract_sift(
    paths: list[Path],
    boxes: list[tuple[float, float, float, float]],
    max_features: int = 1500,
    max_side: int = 1024,
) -> list[LocalKeypoints]:
    detector = cv2.SIFT_create(nfeatures=max_features)  # type: ignore[attr-defined]
    out: list[LocalKeypoints] = []
    for path, box in zip(paths, boxes, strict=True):
        gray = load_crop_gray(path, box, max_side=max_side)
        kps, desc = detector.detectAndCompute(gray, None)
        if not kps or desc is None:
            out.append(LocalKeypoints(np.zeros((0, 2), dtype=np.float32), None))
        else:
            pts = np.array([kp.pt for kp in kps], dtype=np.float32)
            out.append(LocalKeypoints(pts, desc.astype(np.float32)))
    return out


def sift_match_matrix(
    items: list[LocalKeypoints],
    ratio: float = 0.75,
    ransac_thresh: float = 5.0,
) -> tuple[Matrix, Matrix]:
    n = len(items)
    inliers = np.zeros((n, n), dtype=float)
    ratios = np.zeros((n, n), dtype=float)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for i in range(n):
        di = items[i].descriptors
        if di is None or len(di) < 2:
            continue
        for j in range(i + 1, n):
            dj = items[j].descriptors
            if dj is None or len(dj) < 2:
                continue
            raw = matcher.knnMatch(di, dj, k=2)
            good = [
                m
                for pair in raw
                if len(pair) == 2
                for m, sec in [pair]
                if m.distance < ratio * sec.distance
            ]
            if len(good) < 4:
                continue
            src = items[i].points[[m.queryIdx for m in good]]
            dst = items[j].points[[m.trainIdx for m in good]]
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
            count = float(mask.sum()) if mask is not None else 0.0
            norm_val = count / max(min(len(di), len(dj)), 1)
            inliers[i, j] = inliers[j, i] = count
            ratios[i, j] = ratios[j, i] = norm_val
    return inliers, ratios

import numpy as np

from retrieval.protocol import Matrix, cosine


def normalize(x: Matrix) -> Matrix:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def scale_scores(features: Matrix) -> dict[str, Matrix]:
    f = normalize(features)
    n, v, d = f.shape
    flat = f.reshape(n * v, d)
    pairs = (flat @ flat.T).reshape(n, v, n, v)
    scores = {str(i): pairs[:, i, :, i] for i in range(v)}
    for start in (0, 1, 2, 3):
        pool = f[:, start:]
        scores[f"mean{start}"] = cosine(pool.mean(axis=1))
        scores[f"max{start}"] = pairs[:, start:, :, start:].max(axis=(1, 3))
        best = pairs[:, start:, :, start:].max(axis=3).mean(axis=1)
        scores[f"chamfer{start}"] = (best + best.T) / 2
    return scores


def spatial(tokens: Matrix) -> dict[str, Matrix]:
    grid = tokens[:, 1:].reshape(len(tokens), 16, 16, -1)
    result = {}
    for width in (2, 4, 8, 16):
        lo = 8 - width // 2
        center = grid[:, lo : lo + width, lo : lo + width].mean(axis=(1, 2))
        result[str(width)] = cosine(center)
        if width < 16:
            result[f"contrast{width}"] = cosine(center - grid.mean(axis=(1, 2)))
    return result

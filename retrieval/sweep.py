import numpy as np

from retrieval.methods import normalize
from retrieval.protocol import Matrix


def pool_views(features: Matrix, indices: list[int] | None = None) -> Matrix:
    sub = features if indices is None else features[:, indices]
    return normalize(normalize(sub).mean(axis=1))


def concat_features(blocks: list[tuple[Matrix, float]]) -> Matrix:
    parts = [normalize(mat) * weight for mat, weight in blocks]
    return normalize(np.concatenate(parts, axis=-1))


def ridge_scores_matrix(
    vectors: Matrix,
    labels: list[str],
    penalty: float,
    train_idx: list[int],
    query_idx: list[int],
) -> tuple[list[str], Matrix]:
    names = sorted({labels[i] for i in train_idx})
    x_tr = vectors[train_idx]
    targets = np.eye(len(names))[[names.index(labels[i]) for i in train_idx]]
    dual = np.linalg.solve(x_tr @ x_tr.T + penalty * np.eye(len(train_idx)), targets)
    weights = x_tr.T @ dual
    return names, vectors[query_idx] @ weights


def cosine_proto_scores(
    vectors: Matrix,
    labels: list[str],
    train_idx: list[int],
    query_idx: list[int],
) -> tuple[list[str], Matrix]:
    names = sorted({labels[i] for i in train_idx})
    protos = []
    for name in names:
        rows = [i for i in train_idx if labels[i] == name]
        protos.append(normalize(vectors[rows].mean(axis=0)))
    mat = np.asarray(protos, dtype=float)
    return names, vectors[query_idx] @ mat.T


def evaluate_loo_ridge(
    vectors: Matrix, labels: list[str], penalty: float
) -> tuple[int, Matrix, list[str]]:
    n = len(labels)
    names = sorted(set(labels))
    scores = np.zeros((n, len(names)), dtype=float)
    correct = 0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        _, row = ridge_scores_matrix(vectors, labels, penalty, keep, [i])
        scores[i] = row[0]
        if names[int(np.argmax(row[0]))] == labels[i]:
            correct += 1
    return correct, scores, names


def evaluate_loo_proto(
    vectors: Matrix, labels: list[str]
) -> tuple[int, Matrix, list[str]]:
    n = len(labels)
    names = sorted(set(labels))
    scores = np.zeros((n, len(names)), dtype=float)
    correct = 0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        _, row = cosine_proto_scores(vectors, labels, keep, [i])
        scores[i] = row[0]
        if names[int(np.argmax(row[0]))] == labels[i]:
            correct += 1
    return correct, scores, names


def evaluate_kshot(
    vectors: Matrix,
    labels: list[str],
    k_shot: int,
    penalty: float,
    mode: str = "ridge",
    trials: int = 6,
) -> tuple[int, int]:
    names = sorted(set(labels))
    by_cls = {c: [i for i, lbl in enumerate(labels) if lbl == c] for c in names}
    correct = 0
    total = 0
    for t in range(trials):
        train_idx: list[int] = []
        for c in names:
            cls_items = by_cls[c]
            train_idx.extend(cls_items[(t + s) % len(cls_items)] for s in range(k_shot))
        train_set = set(train_idx)
        query_idx = [i for i in range(len(labels)) if i not in train_set]
        if mode == "ridge":
            out_names, mat = ridge_scores_matrix(
                vectors, labels, penalty, train_idx, query_idx
            )
        else:
            out_names, mat = cosine_proto_scores(vectors, labels, train_idx, query_idx)
        for row_idx, q in enumerate(query_idx):
            pred = out_names[int(np.argmax(mat[row_idx]))]
            if pred == labels[q]:
                correct += 1
            total += 1
    return correct, total


def class_max_from_pairwise(
    pair: Matrix, labels: list[str], names: list[str], exclude_self: bool = True
) -> Matrix:
    n = len(labels)
    out = np.zeros((n, len(names)), dtype=float)
    for i in range(n):
        for ci, name in enumerate(names):
            vals = [
                pair[i, j]
                for j in range(n)
                if labels[j] == name and (not exclude_self or j != i)
            ]
            out[i, ci] = max(vals) if vals else 0.0
    return out


def patch_chamfer_matrix(patches: np.ndarray) -> Matrix:
    n = len(patches)
    unit = []
    for i in range(n):
        p = patches[i].astype(np.float32)
        norms = np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        unit.append(p / norms)
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            sim = unit[i] @ unit[j].T
            ab = float(sim.max(axis=1).mean())
            ba = float(sim.max(axis=0).mean())
            val = 0.5 * (ab + ba)
            out[i, j] = out[j, i] = val
    return out


def patch_mutual_nn_matrix(patches: np.ndarray) -> Matrix:
    n = len(patches)
    unit = []
    for i in range(n):
        p = patches[i].astype(np.float32)
        norms = np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
        unit.append(p / norms)
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            sim = unit[i] @ unit[j].T
            nn_i = sim.argmax(axis=1)
            nn_j = sim.argmax(axis=0)
            idx_i = np.arange(len(nn_i))
            mutual = nn_j[nn_i] == idx_i
            score = (
                float(sim[idx_i[mutual], nn_i[mutual]].mean()) if mutual.any() else 0.0
            )
            frac = float(mutual.mean())
            val = score * frac
            out[i, j] = out[j, i] = val
    return out

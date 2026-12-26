import numpy as np

from retrieval.protocol import Matrix


def binary_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def leave_one_class_out_stats(
    scores: Matrix,
    labels: list[str],
    margins: Matrix | None = None,
) -> dict[str, object]:
    classes = sorted(set(labels))
    known_scores: list[float] = []
    known_correct: list[bool] = []
    unknown_scores: list[float] = []
    for held in classes:
        gallery_classes = [c for c in classes if c != held]
        for i, true_label in enumerate(labels):
            class_vals = {
                c: max(
                    float(scores[i, j])
                    for j, lbl in enumerate(labels)
                    if j != i and lbl == c
                )
                for c in gallery_classes
            }
            ordered = sorted(class_vals.items(), key=lambda x: (-x[1], x[0]))
            top_name, top_score = ordered[0]
            if margins is not None:
                val = float(margins[i, ordered[0][0] == top_name])
            else:
                val = top_score
            if true_label == held:
                unknown_scores.append(val)
            else:
                known_scores.append(val)
                known_correct.append(top_name == true_label)
    y_true = [1] * len(known_scores) + [0] * len(unknown_scores)
    y_score = known_scores + unknown_scores
    auroc = binary_auroc(y_true, y_score)
    thresholds = sorted(set(y_score))
    best_f1 = 0.0
    best_point: dict[str, float] = {}
    far_at_90 = 1.0
    frr_at_05 = 1.0
    for thr in thresholds:
        tp = sum(
            s >= thr and c for s, c in zip(known_scores, known_correct, strict=True)
        )
        accept_known = sum(s >= thr for s in known_scores)
        fp = sum(s >= thr for s in unknown_scores)
        recall = tp / max(len(known_scores), 1)
        coverage = accept_known / max(len(known_scores), 1)
        precision = tp / max(accept_known + fp, 1)
        far = fp / max(len(unknown_scores), 1)
        frr = 1.0 - coverage
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        if f1 > best_f1:
            best_f1 = f1
            best_point = {
                "threshold": thr,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "far": far,
                "frr": frr,
                "coverage": coverage,
            }
        if recall >= 0.90:
            far_at_90 = min(far_at_90, far)
        if far <= 0.05:
            frr_at_05 = min(frr_at_05, frr)
    return {
        "auroc": auroc,
        "best_f1": best_point,
        "far_at_90_recall": far_at_90,
        "frr_at_5_far": frr_at_05,
        "known_n": len(known_scores),
        "unknown_n": len(unknown_scores),
        "known_closed_acc": float(np.mean(known_correct)),
    }

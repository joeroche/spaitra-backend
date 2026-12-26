import numpy as np

from retrieval.ocr import clean_ocr, pairwise_ocr_scores
from retrieval.openset import binary_auroc, leave_one_class_out_stats
from retrieval.sweep import evaluate_kshot, evaluate_loo_ridge


def test_ocr_distinguishes_receipts() -> None:
    texts = [
        clean_ocr([{"text": "Vision Care Optometry 732-555-0142", "confidence": 0.9}]),
        clean_ocr([{"text": "Vision Care Optometry 732-555-0142", "confidence": 0.8}]),
        clean_ocr([{"text": "Glamour Hair Salon 908-555-0199", "confidence": 0.9}]),
        clean_ocr([{"text": "Glamour Hair Salon 908-555-0199", "confidence": 0.85}]),
    ]
    mat = pairwise_ocr_scores(texts)
    assert mat[0, 1] > mat[0, 2]
    assert mat[2, 3] > mat[2, 0]


def test_binary_auroc_exact() -> None:
    assert binary_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert binary_auroc([1, 0], [0.5, 0.5]) == 0.5


def test_openset_and_sweep_shapes() -> None:
    rng = np.random.default_rng(7)
    centers = np.eye(4, 8)
    vecs = np.vstack([centers[i // 3] + 0.05 * rng.normal(size=8) for i in range(12)])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    labels = [f"c{i // 3}" for i in range(12)]
    ok, _, _ = evaluate_loo_ridge(vecs, labels, 0.01)
    assert ok == 12
    k_ok, k_tot = evaluate_kshot(vecs, labels, 1, 0.01, trials=3)
    assert k_ok == k_tot
    sim = vecs @ vecs.T
    stats = leave_one_class_out_stats(sim, labels)
    assert float(stats["auroc"]) > 0.95  # type: ignore[arg-type]

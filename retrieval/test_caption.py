import numpy as np
import pytest

from retrieval.caption import (
    aggregate_prompts,
    caption_stats,
    clean_caption,
    corrupt_embeddings,
    evaluate_loo,
    evaluate_one_shot,
)


def test_clean_caption() -> None:
    assert clean_caption('  "a black\n  wallet"  ') == "a black wallet"


def test_aggregate_prompts_excludes_query_and_shifts() -> None:
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = ["a", "a", "b", "b"]
    names = ["a", "b"]
    normal = aggregate_prompts(emb, [1, 2, 3], labels, names, shift=0)
    shifted = aggregate_prompts(emb, [1, 2, 3], labels, names, shift=1)
    np.testing.assert_allclose(normal, np.eye(2))
    np.testing.assert_allclose(shifted, np.array([[0.0, 1.0], [1.0, 0.0]]))


def test_corrupt_embeddings_missing_and_misleading() -> None:
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = ["a", "a", "b", "b"]
    missing = corrupt_embeddings(emb, labels, "missing", 0.5, seed=7)
    assert int((np.linalg.norm(missing, axis=1) == 0).sum()) == 2
    misleading = corrupt_embeddings(emb, labels, "misleading", 0.5, seed=7)
    changed = [i for i in range(4) if not np.allclose(misleading[i], emb[i])]
    assert len(changed) == 2
    with pytest.raises(ValueError, match="unknown"):
        corrupt_embeddings(emb, labels, "other", 0.5, seed=7)


def test_loo_and_one_shot_no_leakage() -> None:
    rng = np.random.default_rng(11)
    labels = ["a", "a", "a", "b", "b", "b"]
    base = np.array([1.0 if label == "a" else -1.0 for label in labels])
    features = np.zeros((6, 10, 4))
    features[:, :, 0] = base[:, None]
    features[:, :, 1:] = 0.05 * rng.normal(size=(6, 10, 3))
    cap_emb = np.zeros((6, 4))
    cap_emb[:, 0] = base
    loo = evaluate_loo(features, cap_emb, labels, weight=16.0)
    assert isinstance(loo["metrics"], dict)
    assert loo["metrics"]["fusion_16"]["errors"] == 0
    perm = evaluate_loo(features, cap_emb, labels, weight=16.0, shift=1)
    perm_metrics = perm["metrics"]
    assert isinstance(perm_metrics, dict)
    assert perm_metrics["auto_text"]["errors"] == 6
    one = evaluate_one_shot(features, cap_emb, labels, weight=16.0)
    assert one["trials"] == 3
    one_metrics = one["metrics"]
    assert isinstance(one_metrics, dict)
    assert one_metrics["fusion_16"]["n"] == 12
    assert one_metrics["fusion_16"]["errors"] == 0


def test_caption_stats() -> None:
    records = [
        {"id": "p00", "caption": "black wallet"},
        {"id": "p01", "caption": "Black wallet"},
        {"id": "p02", "caption": ""},
    ]
    stats = caption_stats(records, ["a", "b", "b"])
    assert stats["empty"] == 1
    assert stats["unique_nonempty"] == 1
    assert stats["cross_label_duplicate_phrases"] == 1

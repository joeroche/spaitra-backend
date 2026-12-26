import numpy as np
import pytest

from retrieval.index import Index
from retrieval.protocol import cosine, evaluate
from retrieval.study import by_label, folds


def test_fit_and_rank() -> None:
    x = np.repeat(np.eye(2), 2, axis=0)[:, None, :]
    labels = ["a", "a", "b", "b"]
    index = Index.fit(x, labels, np.eye(2), 1)
    assert index.rank(x, 16)[2][0][0] == "b"
    visual, text = folds(x, labels, np.eye(2), 1, 0.001)
    np.testing.assert_allclose(text, x[:, 0])
    assert evaluate(by_label(visual, labels, 4), labels, 4)["errors"] == 0
    with pytest.raises(ValueError):
        index.rank(np.zeros_like(x), 16)


def test_analytic_leave_one_out_matches_refit() -> None:
    x = np.random.default_rng(23).normal(size=(8, 1, 5))
    labels = ["a", "b"] * 4
    visual, _ = folds(x, labels, np.eye(2, 5), 1, 0.01)
    inverse = np.linalg.inv(cosine(x[:, 0]) + np.eye(8) * 0.01)
    targets = np.eye(2)[np.arange(8) % 2]
    np.testing.assert_allclose(
        visual, targets - (inverse @ targets) / np.diag(inverse)[:, None], atol=1e-10
    )


def test_no_test_cross_talk() -> None:
    x = np.random.default_rng(2).normal(size=(8, 3, 5))
    index = Index.fit(x[:6], ["a", "b"] * 3, np.eye(2, 5), 2)
    first = index.components(x[6:])[0][0]
    x[-1] *= -1
    np.testing.assert_allclose(index.components(x[6:])[0][0], first)

from pathlib import Path

import numpy as np
import pytest

from retrieval.protocol import cohort, compare, cosine, evaluate


def test_leave_one_out() -> None:
    labels = ["a", "a", "b", "b"]
    assert evaluate(cosine(np.repeat(np.eye(2), 2, axis=0)), labels, 4)["errors"] == 0
    assert evaluate(np.eye(4), labels, 4)["errors"] == 2


def test_gallery_only_and_grouping() -> None:
    scores = np.eye(5)
    scores[3] = [1, 0.9, 0.7, 5, 6]
    result = evaluate(scores, ["a", "a", "b", "b", "a"], 3)
    assert result["errors"] == 1
    assert result["mrr"] == 0.75


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0])
def test_invalid(bad: float) -> None:
    with pytest.raises(ValueError):
        cosine(np.full((3, 2), bad, dtype=float))


def test_duplicate(tmp_path: Path) -> None:
    import json

    from retrieval.protocol import MANIFEST

    for group in json.loads(MANIFEST.read_text())["splits"].values():
        for name in group["train"]:
            (tmp_path / name).touch()
    with pytest.raises(ValueError, match="duplicate"):
        cohort(tmp_path)


def test_regression() -> None:
    assert compare([1, 2, 1], [2, 1, 3]) == {"wins": 1, "losses": 2}
    with pytest.raises(ValueError):
        compare([1], [])

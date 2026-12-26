import io
import tokenize
from pathlib import Path

import pytest

from retrieval.holdout import paired
from retrieval.verify import verify


def test_no_explanatory_comments() -> None:
    for root in ("retrieval", "scripts", "services", "src"):
        for path in Path(root).rglob("*.py"):
            for token in tokenize.generate_tokens(
                io.StringIO(path.read_text()).readline
            ):
                if token.type == tokenize.COMMENT:
                    assert token.string.startswith(("#!", "# type:")), (
                        path,
                        token.start,
                    )


def test_paired_bootstrap() -> None:
    result = paired([2] * 60, [1] * 60)
    assert result["wins"] == 60
    assert result["object_bootstrap_95"] == [1, 1]


def test_reject_missing_traces(tmp_path: Path) -> None:
    ref = Path("retrieval/evidence/holdout.json")
    (tmp_path / "holdout.json").write_bytes(ref.read_bytes())
    (tmp_path / "traces.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible"):
        verify(tmp_path, ref)

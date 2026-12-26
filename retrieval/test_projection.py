import pytest
import torch
from torch.nn import functional as F

from retrieval.projection import OBJECTIVES, loss, train
from visual_memory.learning.trainer import triplet_loss


@pytest.mark.parametrize("name", OBJECTIVES)
def test_valid_gradients(name: str) -> None:
    x = torch.randn(8, 16, requires_grad=True)
    value = loss(F.normalize(x, dim=1), torch.arange(4).repeat_interleave(2), name)
    grad = torch.autograd.grad(value, x)[0]
    assert grad.isfinite().all()
    assert value >= 0


def test_hardest_negative_matches_existing_loss() -> None:
    x = F.normalize(
        torch.tensor([[1.0, 0.0], [0.1, 0.9], [0.9, 0.1], [0.0, 1.0]]), dim=1
    )
    identity = torch.tensor([0, 0, 1, 1])
    negative = (
        (x @ x.T)
        .masked_fill(identity[:, None] == identity[None, :], -torch.inf)
        .argmax(dim=1)
    )
    torch.testing.assert_close(
        loss(x, identity, "triplet"), triplet_loss(x, x[[1, 0, 3, 2]], x[negative])
    )


def test_missing_class() -> None:
    with pytest.raises(ValueError, match="positives"):
        loss(torch.eye(4), torch.arange(4), "triplet")


def test_head_improves_training_objective() -> None:
    x = torch.eye(6)
    labels = torch.arange(3).repeat_interleave(2)
    head = train(x, labels, "hard", 10)
    assert loss(head(x), labels, "hard") < loss(x, labels, "hard")

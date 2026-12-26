from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
from transformers import AutoTokenizer, SiglipTextModel

from retrieval.features import SIG_REV, SIGLIP
from retrieval.protocol import Matrix

DESCRIPTIONS = {
    "glasses_prescription": "a pair of eyeglasses",
    "keys_house": "house keys on a key ring",
    "keys_safe": "a small key",
    "magnesium_bottle": "a plastic pill bottle",
    "receipt_eye_doctor": "a paper receipt",
    "receipt_salon": "a paper receipt",
    "sunglasses_sun": "a pair of sunglasses",
    "wallet_trifold": "a trifold wallet",
    "wallet_zipper": "a zippered wallet",
    "water_bottle": "a water bottle",
}


def text_features(
    names: list[str], descriptions: dict[str, str] | None = None
) -> Matrix:
    if descriptions is None:
        descriptions = DESCRIPTIONS
    tokenizer = cast(Callable[..., Any], AutoTokenizer.from_pretrained)(
        SIGLIP, revision=SIG_REV
    )
    model = SiglipTextModel.from_pretrained(SIGLIP, revision=SIG_REV).eval()
    inputs = tokenizer(
        [f"a photo of {descriptions[n]}." for n in names],
        padding="max_length",
        max_length=64,
        return_tensors="pt",
    )
    with torch.inference_mode():
        return np.asarray(
            model(input_ids=inputs.input_ids).pooler_output.numpy(), dtype=float
        )

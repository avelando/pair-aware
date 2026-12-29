from contextlib import nullcontext
from typing import NamedTuple

import numpy as np
import torch

from pair_aware.schema import NEGATIVE, POSITIVE
from pair_aware.training.data import Encoding, chunk, collate


class Predictions(NamedTuple):
    scores: np.ndarray
    probabilities: np.ndarray


def autocast_context(device: torch.device, precision: str):
    if precision != "bf16":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


@torch.inference_mode()
def predict_logits(
    model: torch.nn.Module,
    encodings: list[Encoding],
    pad_token_id: int,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    device = next(model.parameters()).device
    order = sorted(
        range(len(encodings)), key=lambda index: len(encodings[index]["input_ids"])
    )
    logits = torch.empty((len(encodings), 2), dtype=torch.float64)
    for indices in chunk(order, batch_size):
        inputs = collate([encodings[i] for i in indices], pad_token_id, device)
        output = model(**inputs)
        logits[indices] = output.logits.double().cpu()
    return logits


def to_predictions(logits: torch.Tensor) -> Predictions:
    scores = logits[:, POSITIVE] - logits[:, NEGATIVE]
    return Predictions(scores.numpy(), torch.sigmoid(scores).numpy())

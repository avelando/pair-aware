from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from pair_aware.schema import NEGATIVE, POSITIVE

OBJECTIVES = ("ce", "margin", "logistic", "contrastive")
RANKING_OBJECTIVES = ("margin", "logistic")
CONTRAST_SETS = ("all", "opposite")


class ObjectiveOutput(NamedTuple):
    total: torch.Tensor
    ce: torch.Tensor
    relation: torch.Tensor


@dataclass(frozen=True)
class RelationalObjective:
    name: str
    ce_weight: float = 1.0
    relation_weight: float = 1.0
    margin: float = 1.0
    temperature: float = 0.1
    contrast_set: str = "all"

    def __post_init__(self) -> None:
        if self.name not in OBJECTIVES:
            raise ValueError(f"Unknown objective: {self.name}")
        if self.contrast_set not in CONTRAST_SETS:
            raise ValueError(f"Unknown contrast set: {self.contrast_set}")
        if self.ce_weight < 0 or self.relation_weight < 0:
            raise ValueError("Loss weights must not be negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.ce_weight == 0 and self.name not in RANKING_OBJECTIVES:
            raise ValueError("ce_weight may only be 0 for ranking objectives")
        if self.ce_weight == 0 and self.relation_weight == 0:
            raise ValueError("At least one loss weight must be positive")

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor, embeddings: torch.Tensor) -> ObjectiveOutput:
        if logits.dtype != torch.float64:
            logits = logits.float()
        ce = F.cross_entropy(logits, labels)
        relation = self._relation(logits, labels, embeddings)
        total = self.ce_weight * ce + self.relation_weight * relation
        return ObjectiveOutput(total, ce, relation)

    def _relation(self, logits: torch.Tensor, labels: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor:
        if self.name == "ce":
            return logits.new_zeros(())
        if self.name == "contrastive":
            return supervised_contrastive_loss(embeddings, labels, self.temperature, self.contrast_set)
        differences = _pair_differences(logits, labels)
        if self.name == "margin":
            return F.relu(self.margin - differences).mean()
        return F.softplus(-differences).mean()


def _pair_differences(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    _validate_pair_layout(labels)
    half = len(labels) // 2
    scores = logits[:, POSITIVE] - logits[:, NEGATIVE]
    return scores[:half] - scores[half:]


def _validate_pair_layout(labels: torch.Tensor) -> None:
    half = len(labels) // 2
    valid = (
        len(labels) > 0
        and len(labels) % 2 == 0
        and bool((labels[:half] == POSITIVE).all())
        and bool((labels[half:] == NEGATIVE).all())
    )
    if not valid:
        raise ValueError("Pair losses require the layout [p1..pk, n1..nk]")


def supervised_contrastive_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, temperature: float, contrast_set: str = "all"
) -> torch.Tensor:
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        if embeddings.dtype != torch.float64:
            embeddings = embeddings.float()
        normalized = F.normalize(embeddings, dim=-1)
        similarity = normalized @ normalized.T / temperature
        itself = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        positives = (labels[:, None] == labels[None, :]) & ~itself
        counts = positives.sum(dim=1)
        anchors = counts > 0
        if not anchors.any():
            return normalized.sum() * 0.0
        valid = similarity[anchors].masked_fill(itself[anchors], float("-inf"))
        if contrast_set == "all":
            log_probability = F.log_softmax(valid, dim=1)
        else:
            opposite = valid.masked_fill(positives[anchors], float("-inf")).logsumexp(dim=1, keepdim=True)
            log_probability = valid - torch.logaddexp(valid, opposite)
        log_probability = log_probability.masked_fill(~positives[anchors], 0.0)
        return -(log_probability.sum(dim=1) / counts[anchors]).mean()

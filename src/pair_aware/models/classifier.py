from typing import NamedTuple

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    PreTrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from pair_aware.models.registry import WITHOUT_SAFETENSORS

ATTENTION_IMPLEMENTATIONS = {"bert": "sdpa"}


class ClassifierOutput(NamedTuple):
    logits: torch.Tensor
    embedding: torch.Tensor


class Classifier(nn.Module):
    def __init__(self, encoder: PreTrainedModel) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(_dropout_probability(encoder.config))
        self.head = nn.Linear(encoder.config.hidden_size, 2)

    def initialize_head(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        weight = torch.empty(self.head.weight.shape).normal_(
            0.0, self.encoder.config.initializer_range, generator=generator
        )
        with torch.no_grad():
            self.head.weight.copy_(weight)
            self.head.bias.zero_()

    def forward(self, **inputs: torch.Tensor) -> ClassifierOutput:
        embedding = self.encoder(**inputs).last_hidden_state[:, 0]
        with torch.autocast(device_type=embedding.device.type, enabled=False):
            embedding = embedding.float()
            logits = self.head(self.dropout(embedding))
        return ClassifierOutput(logits, embedding)


def _dropout_probability(config: PreTrainedConfig) -> float:
    probability = getattr(config, "classifier_dropout", None)
    return config.hidden_dropout_prob if probability is None else probability


def load_classifier(name: str, revision: str | None) -> Classifier:
    config = AutoConfig.from_pretrained(name, revision=revision)
    options = {"add_pooling_layer": False} if config.model_type == "bert" else {}
    if name in WITHOUT_SAFETENSORS:
        options["use_safetensors"] = False
    encoder = AutoModel.from_pretrained(
        name,
        revision=revision,
        dtype=torch.float32,
        attn_implementation=ATTENTION_IMPLEMENTATIONS.get(config.model_type, "eager"),
        **options,
    )
    return Classifier(encoder.float())


def load_tokenizer(name: str, revision: str | None) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(name, revision=revision)

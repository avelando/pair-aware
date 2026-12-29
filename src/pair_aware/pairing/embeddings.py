import gc
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from pair_aware.pairing.tables import split_by_label
from pair_aware.paths import ARTIFACTS_DIR

DEFAULT_ENCODER = "intfloat/multilingual-e5-base"
DEFAULT_ENCODER_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
ENCODER_PREFIXES = {DEFAULT_ENCODER: "query: "}
ENCODER_MAX_LENGTH = 512
ENCODER_BATCH_SIZE = 32

Embedder = Callable[[list[str]], np.ndarray]


def compute_similarity(
    train: pd.DataFrame,
    name: str = DEFAULT_ENCODER,
    revision: str = DEFAULT_ENCODER_REVISION,
    cache_dir: Path = ARTIFACTS_DIR / "cache",
    embed: Embedder | None = None,
) -> np.ndarray:
    _require_train_only(train)
    positives, negatives = split_by_label(train)
    texts = positives["text"].tolist() + negatives["text"].tolist()
    embeddings = _cached_embeddings(texts, name, revision, cache_dir, embed)
    count = len(positives)
    return embeddings[:count] @ embeddings[count:].T


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
    return torch.nn.functional.normalize(pooled, dim=-1)


def _require_train_only(frame: pd.DataFrame) -> None:
    if "split" not in frame.columns or not (frame["split"] == "train").all():
        raise ValueError("Only train texts may be embedded")


def _content_hash(texts: list[str], name: str, revision: str) -> str:
    payload = [name, revision, ENCODER_PREFIXES.get(name, ""), ENCODER_MAX_LENGTH, texts]
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cached_embeddings(
    texts: list[str],
    name: str,
    revision: str,
    cache_dir: Path,
    embed: Embedder | None,
) -> np.ndarray:
    if embed is not None:
        return np.asarray(embed(texts), dtype=np.float32)
    path = Path(cache_dir) / f"embeddings-{_content_hash(texts, name, revision)}.npy"
    if path.exists():
        return np.load(path)
    embeddings = np.asarray(_encode(texts, name, revision), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    np.save(temporary, embeddings)
    temporary.replace(path)
    return embeddings


def _encode(texts: list[str], name: str, revision: str) -> np.ndarray:
    if name not in ENCODER_PREFIXES:
        raise ValueError(f"No prefix and pooling registered for encoder {name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision, dtype=torch.float32)
    model.to(device).eval()
    prefixed = [ENCODER_PREFIXES[name] + text for text in texts]
    order = sorted(range(len(prefixed)), key=lambda index: len(prefixed[index]))
    batches = [
        _encode_batch(model, tokenizer, [prefixed[i] for i in chunk], device)
        for chunk in _chunks(order, ENCODER_BATCH_SIZE)
    ]
    embeddings = np.concatenate(batches)[np.argsort(order)]
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings


def _chunks(items: list[int], size: int) -> list[list[int]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


@torch.inference_mode()
def _encode_batch(model, tokenizer, texts: list[str], device: torch.device) -> np.ndarray:
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=ENCODER_MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    hidden = model(**inputs).last_hidden_state
    return mean_pool(hidden, inputs["attention_mask"]).cpu().numpy()

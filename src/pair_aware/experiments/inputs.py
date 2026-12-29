import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.hashing import bytes_sha256, file_sha256, value_sha256
from pair_aware.experiments.matrix import RunSpec
from pair_aware.pairing import (
    DEFAULT_ENCODER,
    DEFAULT_ENCODER_REVISION,
    build_pairs,
    compute_similarity,
    embeddings,
    select_fraction,
    split_by_label,
)


@dataclass
class PairSet:
    pairs: pd.DataFrame | None
    record: dict


def lowercased(frame: pd.DataFrame, lowercase: bool) -> pd.DataFrame:
    return frame.assign(text=frame["text"].str.lower()) if lowercase else frame


def training_subset(train: pd.DataFrame, spec: RunSpec) -> pd.DataFrame:
    return select_fraction(lowercased(train, spec.lowercase), spec.fraction, spec.seed)


def similarity_path(train: pd.DataFrame, cache_dir: Path) -> Path:
    positives, negatives = split_by_label(train)
    content = [frame[["example_id", "text"]].to_numpy().tolist() for frame in (positives, negatives)]
    code = file_sha256(Path(embeddings.__file__))
    key = value_sha256([DEFAULT_ENCODER, DEFAULT_ENCODER_REVISION, code, content])
    return Path(cache_dir) / f"similarity-{key}.npy"


def store_similarity(train: pd.DataFrame, cache_dir: Path) -> None:
    path = similarity_path(train, cache_dir)
    if path.exists():
        return
    matrix = compute_similarity(train, cache_dir=cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")
    np.save(temporary, matrix)
    temporary.replace(path)


def load_similarity(train: pd.DataFrame, cache_dir: Path) -> tuple[np.ndarray, str]:
    path = similarity_path(train, cache_dir)
    if not path.is_file():
        raise CampaignError("Similarity is not cached; run pair_aware.experiments.prepare_similarity first")
    return np.load(path), file_sha256(path)


def pair_table_sha256(pairs: pd.DataFrame) -> str:
    ordered = pairs.sort_values("positive_id")[["positive_id", "negative_id"]]
    return bytes_sha256(ordered.to_csv(index=False).encode("utf-8"))


def similarity_record(pairs: pd.DataFrame, matrix_sha256: str) -> dict:
    return {
        "encoder": DEFAULT_ENCODER,
        "revision": DEFAULT_ENCODER_REVISION,
        "matrix_sha256": matrix_sha256,
        "diagnostics": pairs.attrs["diagnostics"],
    }


def make_pairs(train: pd.DataFrame, spec: RunSpec, cache_dir: Path) -> PairSet:
    if spec.strategy == "individual":
        return PairSet(None, {"pairs_sha256": None})
    similarity, matrix_sha256 = None, None
    if spec.strategy == "similarity":
        similarity, matrix_sha256 = load_similarity(train, cache_dir)
    pairs = build_pairs(train, spec.strategy, spec.seed, similarity)
    record = {"pairs_sha256": pair_table_sha256(pairs)}
    if spec.strategy == "similarity":
        record["similarity"] = similarity_record(pairs, matrix_sha256)
    return PairSet(pairs, record)

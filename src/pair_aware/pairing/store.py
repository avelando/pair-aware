import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from pair_aware.pairing import embeddings
from pair_aware.pairing.diagnostics import describe_tables, normalize_embeddings
from pair_aware.pairing.tables import (
    PAIR_COLUMNS,
    PAIR_STRATEGIES,
    build_epoch_pairs,
    build_pairs,
    split_by_label,
)

CONTENT_COLUMNS = ["example_id", "label", "pair_id", "group_id", "text"]
SEEDED_STRATEGIES = ("random", "random_dynamic")
ASSIGNMENT_STRATEGIES = ("similarity", "dissimilarity", "matched")


class PairsNotPreparedError(LookupError):
    pass


@dataclass(frozen=True)
class PairArtifact:
    tables: list[pd.DataFrame]
    sha256: str
    key: str
    record: dict


def resolve_pairs(
    train: pd.DataFrame,
    strategy: str,
    seed: int,
    epochs: int,
    store_dir: Path,
    embed: embeddings.Embedder | None = None,
    *,
    require_prepared: bool = False,
) -> PairArtifact:
    if strategy not in PAIR_STRATEGIES:
        raise ValueError(f"Unknown pairing strategy: {strategy}")
    if strategy == "random_dynamic" and epochs < 1:
        raise ValueError("epochs must be positive")
    positives, negatives = split_by_label(train)
    rows = pd.concat([positives, negatives])[CONTENT_COLUMNS]
    source_sha256 = _source_sha256()
    identity: dict = {
        "strategy": strategy,
        "train_sha256": _sha256(rows.to_json(orient="values", force_ascii=False).encode("utf-8")),
        "encoder": embeddings.encoder_identity() | {"provided": embed is not None},
        "source_sha256": source_sha256,
    }
    if strategy in SEEDED_STRATEGIES:
        identity["seed"] = seed
    if strategy == "random_dynamic":
        identity["epochs"] = epochs
    key = _sha256(_json_bytes(identity))
    directory = Path(store_dir) / key
    if require_prepared:
        artifact = _load(directory, key, identity)
        if artifact is None:
            raise PairsNotPreparedError(f"No valid prepared pair table for {strategy} with {len(train)} texts: {key}")
        return artifact
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        artifact = _load(directory, key, identity)
        if artifact is not None:
            return artifact
        texts = rows["text"].tolist()
        vectors = np.asarray(
            embed(texts) if embed is not None else embeddings.embed_texts(texts, store_dir),
            dtype=embeddings.VECTOR_DTYPE,
        )
        normalized = normalize_embeddings(vectors, len(texts))
        tables, nearest = _build(train, strategy, seed, epochs, normalized)
        diagnostics = describe_tables(positives, negatives, tables, normalized, nearest)
        csv = _csv_bytes(tables, strategy == "random_dynamic")
        sha256 = _sha256(csv)
        record = identity | {
            "key": key,
            "sha256": sha256,
            "embeddings_sha256": _sha256(vectors.tobytes()),
            "diagnostics": diagnostics,
        }
        record["record_sha256"] = _sha256(_json_bytes(record))
        _replace(directory / "pairs.csv", csv)
        _replace(directory / "record.json", _json_bytes(record))
        return PairArtifact(tables, sha256, key, record)


def _build(
    train: pd.DataFrame, strategy: str, seed: int, epochs: int, normalized: np.ndarray
) -> tuple[list[pd.DataFrame], np.ndarray | None]:
    if strategy == "random_dynamic":
        return build_epoch_pairs(train, seed, epochs), None
    if strategy not in ASSIGNMENT_STRATEGIES:
        return [build_pairs(train, strategy, seed)], None
    positives, negatives = np.split(normalized, [len(train) // 2])
    similarity = positives @ negatives.T
    nearest = similarity.max(axis=1)
    return [build_pairs(train, strategy, seed, similarity)], nearest


def _csv_bytes(tables: list[pd.DataFrame], dynamic: bool) -> bytes:
    table = tables[0]
    if dynamic:
        table = pd.concat(
            [pairs.assign(epoch=epoch) for epoch, pairs in enumerate(tables, start=1)],
            ignore_index=True,
        )
    return table.to_csv(index=False).encode("utf-8")


def _load(directory: Path, key: str, identity: dict) -> PairArtifact | None:
    try:
        record = json.loads((directory / "record.json").read_bytes())
        if not isinstance(record, dict):
            return None
        digest = record.pop("record_sha256", None)
        if digest != _sha256(_json_bytes(record)) or record.get("key") != key:
            return None
        if any(record.get(name) != value for name, value in identity.items()):
            return None
        csv = (directory / "pairs.csv").read_bytes()
        sha256 = _sha256(csv)
        if record.get("sha256") != sha256:
            return None
        tables = _read_tables(csv, identity.get("epochs"))
        record["record_sha256"] = digest
        return PairArtifact(tables, sha256, key, record)
    except (OSError, ValueError):
        return None


def _read_tables(csv: bytes, epochs: int | None) -> list[pd.DataFrame]:
    table = pd.read_csv(BytesIO(csv), dtype=dict.fromkeys(PAIR_COLUMNS, str), keep_default_na=False)
    if epochs is None:
        if tuple(table.columns) != PAIR_COLUMNS:
            raise ValueError("Invalid pair CSV columns")
        return [table]
    if tuple(table.columns) != (*PAIR_COLUMNS, "epoch"):
        raise ValueError("Invalid dynamic pair CSV columns")
    groups = list(table.groupby("epoch"))
    if [epoch for epoch, _ in groups] != list(range(1, epochs + 1)):
        raise ValueError("Invalid pair CSV epochs")
    return [rows.drop(columns="epoch").reset_index(drop=True) for _, rows in groups]


def _source_sha256() -> str:
    directory = Path(__file__).parent
    sources = {path.name: _sha256(path.read_bytes()) for path in directory.glob("*.py")}
    return _sha256(_json_bytes(sources))


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

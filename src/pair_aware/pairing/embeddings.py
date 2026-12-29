import fcntl
import gc
import hashlib
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

DEFAULT_ENCODER = "intfloat/multilingual-e5-base"
DEFAULT_ENCODER_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
ENCODER_PREFIX = "query: "
ENCODER_MAX_LENGTH = 512
ENCODER_POOLING = "attention_mask_mean"
ENCODER_NORMALIZATION = "l2"
ENCODER_BATCH_SIZE = 32
CACHE_QUERY_SIZE = 512
VECTOR_DTYPE = np.dtype("<f4")

Embedder = Callable[[list[str]], np.ndarray]


def encoder_identity() -> dict:
    return {
        "name": DEFAULT_ENCODER,
        "revision": DEFAULT_ENCODER_REVISION,
        "prefix": ENCODER_PREFIX,
        "max_length": ENCODER_MAX_LENGTH,
        "pooling": ENCODER_POOLING,
        "normalization": ENCODER_NORMALIZATION,
    }


def ensure_embeddings(texts: list[str], store_dir: Path) -> int:
    _, encoded = _resolve_embeddings(texts, store_dir, allow_encoding=True)
    return encoded


def embed_texts(texts: list[str], store_dir: Path, allow_encoding: bool) -> np.ndarray:
    vectors, _ = _resolve_embeddings(texts, store_dir, allow_encoding)
    return np.stack([np.frombuffer(vectors[_text_sha256(text)], dtype=VECTOR_DTYPE) for text in texts])


def _resolve_embeddings(texts: list[str], store_dir: Path, allow_encoding: bool) -> tuple[dict[str, bytes], int]:
    if not texts:
        return {}, 0
    requested = {_text_sha256(text): text for text in texts}
    directory = _cache_directory(store_dir)
    if not allow_encoding:
        vectors = _lookup(directory, set(requested))
        missing = len(requested) - len(vectors)
        if missing:
            raise ValueError(
                f"Missing {missing} cached training embeddings in {directory}. Run ensure_embeddings first"
            )
        return vectors, 0
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        vectors = _lookup(directory, set(requested))
        missing_keys = sorted(requested.keys() - vectors.keys())
        if missing_keys:
            added = _encode_missing(requested, missing_keys)
            _write_shard(directory, added)
            vectors.update(added)
    return vectors, len(missing_keys)


def _cache_directory(store_dir: Path) -> Path:
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = json.dumps([encoder_identity(), source], sort_keys=True).encode("utf-8")
    return Path(store_dir) / "embeddings" / hashlib.sha256(identity).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lookup(directory: Path, keys: set[str]) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for shard in sorted(directory.glob("*.sqlite")):
        if not keys:
            break
        _read_shard(shard, sorted(keys), found)
        keys.difference_update(found)
    return found


def _read_shard(shard: Path, keys: list[str], found: dict[str, bytes]) -> None:
    try:
        with closing(sqlite3.connect(shard.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as database:
            for start in range(0, len(keys), CACHE_QUERY_SIZE):
                chunk = keys[start : start + CACHE_QUERY_SIZE]
                placeholders = ", ".join("?" for _ in chunk)
                rows = database.execute(
                    f"SELECT text_sha256, vector, vector_sha256 FROM embeddings WHERE text_sha256 IN ({placeholders})",
                    chunk,
                )
                for key, vector, digest in rows:
                    if isinstance(vector, bytes) and _vector_checksum(key, vector) == digest:
                        found[key] = vector
    except sqlite3.DatabaseError:
        pass


def _encode_missing(requested: dict[str, str], keys: list[str]) -> dict[str, bytes]:
    vectors = np.asarray(_encode([requested[key] for key in keys]), dtype=VECTOR_DTYPE)
    if vectors.ndim != 2 or vectors.shape[0] != len(keys) or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError("Encoder must return one finite vector per requested text")
    return {key: vector.tobytes() for key, vector in zip(keys, vectors, strict=True)}


def _vector_checksum(key: str, vector: bytes) -> bytes:
    return hashlib.sha256(key.encode("ascii") + vector).digest()


def _write_shard(directory: Path, vectors: dict[str, bytes]) -> None:
    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with closing(sqlite3.connect(path)) as database, database:
            database.execute(
                "CREATE TABLE embeddings (text_sha256 TEXT PRIMARY KEY, vector BLOB, vector_sha256 BLOB) WITHOUT ROWID"
            )
            database.executemany(
                "INSERT INTO embeddings VALUES (?, ?, ?)",
                [(key, vector, _vector_checksum(key, vector)) for key, vector in vectors.items()],
            )
        path.replace(path.with_suffix(".sqlite"))
    finally:
        path.unlink(missing_ok=True)


def _encode(texts: list[str]) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_ENCODER, revision=DEFAULT_ENCODER_REVISION)
    model = AutoModel.from_pretrained(DEFAULT_ENCODER, revision=DEFAULT_ENCODER_REVISION, dtype=torch.float32)
    model.to(device).eval()
    prefixed = [ENCODER_PREFIX + text for text in texts]
    order = sorted(range(len(prefixed)), key=lambda index: len(prefixed[index]))
    batches = [
        _encode_batch(model, tokenizer, [prefixed[i] for i in order[start : start + ENCODER_BATCH_SIZE]], device)
        for start in range(0, len(order), ENCODER_BATCH_SIZE)
    ]
    embeddings = np.concatenate(batches)[np.argsort(order)]
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embeddings


@torch.inference_mode()
def _encode_batch(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, texts: list[str], device: torch.device
) -> np.ndarray:
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=ENCODER_MAX_LENGTH,
        return_tensors="pt",
    ).to(device)
    hidden = model(**inputs).last_hidden_state
    weights = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
    return torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()

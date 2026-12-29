import re
from pathlib import Path

import pandas as pd

from pair_aware.experiments.hashing import bytes_sha256, file_sha256
from pair_aware.results.atomic import write_atomic
from pair_aware.results.writer import encode_json

SUFFIXES = {"ids": ".json", "pairs": ".csv"}


def path_for(root: Path, kind: str, digest: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid registry SHA-256")
    return root / "registry" / kind / f"{digest}{SUFFIXES[kind]}"


def register(root: Path, kind: str, content: bytes) -> dict:
    digest = bytes_sha256(content)
    path = path_for(root, kind, digest)
    if path.exists() or path.is_symlink():
        if path.is_symlink() or file_sha256(path) != digest:
            raise ValueError(f"Registry entry is corrupted: {path}")
    else:
        write_atomic(path, content, digest)
    return {"sha256": digest, "path": path.relative_to(root).as_posix()}


def ids_content(frame: pd.DataFrame) -> bytes:
    return encode_json(sorted(frame["example_id"])).encode()


def ids_sha256(frame: pd.DataFrame) -> str:
    return bytes_sha256(ids_content(frame))


def register_ids(root: Path, frame: pd.DataFrame) -> dict:
    return register(root, "ids", ids_content(frame))


def verify_reference(root: Path, kind: str, reference: dict) -> Path:
    path = path_for(root, kind, reference["sha256"])
    if (
        reference["path"] != path.relative_to(root).as_posix()
        or path.is_symlink()
        or file_sha256(path) != reference["sha256"]
    ):
        raise ValueError(f"Invalid {kind} registry reference: {path}")
    return path

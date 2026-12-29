import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

LIBRARIES = (
    "huggingface-hub",
    "nltk",
    "numpy",
    "pandas",
    "protobuf",
    "pyyaml",
    "safetensors",
    "scikit-learn",
    "scipy",
    "sentencepiece",
    "threadpoolctl",
    "tokenizers",
    "torch",
    "tqdm",
    "transformers",
)


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def value_sha256(value: object) -> str:
    return bytes_sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def source_hashes(root: Path, source_dir: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(source_dir.rglob("*.py"))}


def library_versions() -> dict[str, str]:
    versions = {name: metadata.version(name) for name in LIBRARIES}
    return {"python": platform.python_version(), **versions}

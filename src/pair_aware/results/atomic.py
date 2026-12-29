import os
import tempfile
from pathlib import Path

from pair_aware.experiments.hashing import file_sha256


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def ensure_directory(path: Path) -> None:
    if path.is_dir():
        return
    ensure_directory(path.parent)
    path.mkdir(exist_ok=True)
    sync_directory(path.parent)


def write_atomic(path: Path, content: bytes, sha256: str | None = None) -> None:
    ensure_directory(path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            if sha256 is None:
                staging.replace(path)
            else:
                try:
                    os.link(staging, path)
                except FileExistsError:
                    if path.is_symlink() or file_sha256(path) != sha256:
                        raise ValueError(f"Registry entry is corrupted: {path}") from None
            sync_directory(path.parent)
        finally:
            staging.unlink(missing_ok=True)

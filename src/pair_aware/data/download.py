import hashlib
import io
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

from pair_aware.data.storage import write_atomically

USER_AGENT = "generic-fetch/1.0"
TIMEOUT_SECONDS = 300


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    for path in files:
        line = f"{path.relative_to(directory).as_posix()} {file_sha256(path)}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def extract_members(archive: bytes, pattern: str, directory: Path) -> None:
    matcher = re.compile(pattern)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            relative = member.name.split("/", 1)[-1]
            if member.isfile() and matcher.fullmatch(relative):
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Archive member has no file data: {relative}")
                with source:
                    write_atomically(directory / relative, source.read())


def verify(name: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {name}: expected {expected}, found {actual}")


def ensure_file(entry: dict, directory: Path) -> str:
    path = directory / entry["name"]
    if not path.exists():
        content = fetch_bytes(entry["url"])
        verify(entry["name"], hashlib.sha256(content).hexdigest(), entry["sha256"])
        write_atomically(path, content)
    actual = file_sha256(path)
    verify(entry["name"], actual, entry["sha256"])
    return actual


def ensure_tree(entry: dict, directory: Path) -> str:
    root = directory / entry["name"]
    if not root.exists():
        staging = directory / ".part"
        shutil.rmtree(staging, ignore_errors=True)
        extract_members(fetch_bytes(entry["url"]), entry["members"], staging)
        (staging / entry["name"]).replace(root)
        shutil.rmtree(staging)
    actual = tree_sha256(root)
    verify(entry["name"], actual, entry["sha256"])
    return actual


def ensure_raw(specification: dict, directory: Path) -> dict[str, str]:
    checksums = {}
    for entry in specification["files"]:
        ensure = ensure_tree if "members" in entry else ensure_file
        checksums[entry["name"]] = ensure(entry, directory)
    return checksums

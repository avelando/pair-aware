import json
import shutil
from pathlib import Path

from pair_aware.results.layout import COMPLETED_FILE, CONFIG_FILE, RUNTIME_FILE, TEMPORARY_PREFIX
from pair_aware.results.writer import run_directory

ABSENT = "absent"
MATCHING = "matching"
STALE = "stale"


def read_document(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_state(root: Path, identity: dict, fingerprint: str) -> str:
    directory = run_directory(root, identity)
    if not (directory / COMPLETED_FILE).is_file():
        return ABSENT
    document = read_document(directory / CONFIG_FILE)
    if document is None:
        return STALE
    return MATCHING if document.get("config", {}).get("fingerprint") == fingerprint else STALE


def stored_seconds(root: Path, identity: dict) -> float | None:
    document = read_document(run_directory(root, identity) / RUNTIME_FILE)
    return None if document is None else document.get("total_seconds")


def remove_leftovers(root: Path, identity: dict) -> None:
    parent = run_directory(root, identity).parent
    for path in parent.glob(f"{TEMPORARY_PREFIX}{identity['seed']}.*"):
        if path.is_dir() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()):
            shutil.rmtree(path)

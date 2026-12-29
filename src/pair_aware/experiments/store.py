import shutil
import uuid
from pathlib import Path

from pair_aware.results.atomic import ensure_directory, sync_directory
from pair_aware.results.integrity import check_marker, check_semantics
from pair_aware.results.layout import COMPLETED_FILE, TEMPORARY_PREFIX
from pair_aware.results.loader import read_run
from pair_aware.results.writer import run_directory

PENDING = "pending"
COMPLETE = "complete"
INTERRUPTED = "interrupted"
INCOMPATIBLE = "incompatible"
CORRUPTED = "corrupted"


def leftovers(root: Path, identity: dict) -> list[Path]:
    return list(run_directory(root, identity).parent.glob(f"{TEMPORARY_PREFIX}{identity['seed']}.*"))


def inspect_run(
    root: Path,
    identity: dict,
    fingerprint: str | None = None,
    expected_signature: str | None = None,
) -> tuple[str, str]:
    path = run_directory(root, identity)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        return CORRUPTED, "Invalid run directory"
    if not path.exists():
        return (INTERRUPTED, "Unpublished staging directory") if leftovers(root, identity) else (PENDING, "")
    if not (path / COMPLETED_FILE).exists() and not (path / COMPLETED_FILE).is_symlink():
        if (path / "completed").exists():
            return INCOMPATIBLE, "Legacy completion marker"
        return INTERRUPTED, "Completion marker is missing"
    try:
        check_marker(path)
        run = read_run(root, path)
        if fingerprint is not None and run.config.get("fingerprint") != fingerprint:
            return INCOMPATIBLE, "Run fingerprint differs from the expected fingerprint"
        check_semantics(run, expected_signature)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return CORRUPTED, str(error)
    return COMPLETE, ""


def run_state(
    root: Path,
    identity: dict,
    fingerprint: str | None = None,
    expected_signature: str | None = None,
) -> str:
    return inspect_run(root, identity, fingerprint, expected_signature)[0]


def quarantine(root: Path, identity: dict, destination: Path) -> None:
    existing = run_directory(root, identity)
    target = destination / uuid.uuid4().hex / existing.relative_to(root)
    ensure_directory(target.parent)
    shutil.move(existing, target)
    sync_directory(existing.parent)
    sync_directory(target.parent)


def clear_interrupted(root: Path, identity: dict) -> None:
    target = run_directory(root, identity)
    for path in (target, *leftovers(root, identity)):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            sync_directory(path.parent)

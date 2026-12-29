import json
from pathlib import Path

from pair_aware.experiments.errors import PreflightError
from pair_aware.experiments.gitstate import changed_paths, current_commit, is_committed
from pair_aware.experiments.hashing import file_sha256, library_versions, source_hashes
from pair_aware.experiments.project import Project


def lock_path(config_path: Path) -> Path:
    return Path(config_path).with_suffix(".lock.json")


def snapshot(project: Project, config_path: Path, planned: int, corpora: dict[str, str]) -> dict:
    return {
        "config_sha256": file_sha256(config_path),
        "corpora_sha256": corpora,
        "uv_lock_sha256": file_sha256(project.uv_lock),
        "sources_sha256": source_hashes(project.root, project.source_dir),
        "planned_runs": planned,
        "versions": library_versions(),
    }


def relative_to_root(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise PreflightError(f"{path.name} lies outside the project") from error


def read_lock(path: Path) -> dict:
    if not path.is_file():
        raise PreflightError(f"Configuration is not frozen: {path.name} is missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise PreflightError(f"{path.name} is not valid JSON") from error


def differences(locked: object, actual: object) -> str:
    if not isinstance(locked, dict) or not isinstance(actual, dict):
        return ""
    names = sorted(key for key in set(locked) | set(actual) if locked.get(key) != actual.get(key))
    return f" ({', '.join(names[:5])})"


def check_snapshot(locked: dict, actual: dict) -> None:
    mismatched = [
        f"{name}{differences(locked.get(name), value)}" for name, value in actual.items() if locked.get(name) != value
    ]
    if mismatched:
        raise PreflightError(f"Frozen state differs in: {'; '.join(mismatched)}")


def check_tree(project: Project) -> None:
    changed = changed_paths(project.root)
    if changed is None:
        raise PreflightError("Git status is not available")
    allowed = relative_to_root(project.root, project.official_dir) + "/"
    dirty = [path for path in changed if not path.startswith(allowed)]
    if dirty:
        raise PreflightError(f"Git tree is not clean: {', '.join(dirty[:5])}")


def verify(project: Project, config_path: Path, planned: int, corpora: dict[str, str]) -> str:
    path = lock_path(config_path)
    locked = read_lock(path)
    check_snapshot(locked, snapshot(project, config_path, planned, corpora))
    if not is_committed(project.root, relative_to_root(project.root, path)):
        raise PreflightError(f"{path.name} is not committed")
    check_tree(project)
    commit = current_commit(project.root)
    if commit is None:
        raise PreflightError("Cannot determine the current commit")
    return commit

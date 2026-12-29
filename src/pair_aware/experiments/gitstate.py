import os
import subprocess
from pathlib import Path


def git(root: Path, *arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )


def current_commit(root: Path) -> str | None:
    completed = git(root, "rev-parse", "HEAD")
    return completed.stdout.decode().strip() if completed.returncode == 0 else None


def changed_paths(root: Path) -> list[str] | None:
    completed = git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if completed.returncode != 0:
        return None
    fields = iter(completed.stdout.decode().split("\0"))
    paths = []
    for field in fields:
        if not field:
            continue
        paths.append(field[3:])
        if any(code in "RC" for code in field[:2]):
            paths.append(next(fields))
    return paths

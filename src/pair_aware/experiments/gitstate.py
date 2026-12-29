import subprocess
from pathlib import Path


def git(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, check=False)


def current_commit(root: Path) -> str | None:
    completed = git(root, "rev-parse", "HEAD")
    return completed.stdout.decode().strip() if completed.returncode == 0 else None


def is_committed(root: Path, relative: str) -> bool:
    completed = git(root, "show", f"HEAD:{relative}")
    return completed.returncode == 0 and completed.stdout == (root / relative).read_bytes()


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
        if field[0] in "RC":
            paths.append(next(fields))
    return paths

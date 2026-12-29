import shutil
from pathlib import Path

from pair_aware.experiments.errors import PreflightError
from pair_aware.experiments.gpu import GpuGuard
from pair_aware.experiments.project import Project

GIB = 1024**3
MIN_FREE_DISK_BYTES = 10 * GIB
MIN_MEMORY_BYTES = {"cpu": 2 * GIB, "gpu": 4 * GIB}


def free_disk(path: Path) -> int:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def available_memory() -> int:
    info = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    host = next(int(row.split()[1]) * 1024 for row in info if row.startswith("MemAvailable:"))
    cgroup = Path("/sys/fs/cgroup")
    limit = cgroup / "memory.max"
    if not limit.is_file():
        return host
    ceiling = limit.read_text(encoding="utf-8").strip()
    if ceiling == "max":
        return host
    used = int((cgroup / "memory.current").read_text(encoding="utf-8"))
    stats = dict(row.split() for row in (cgroup / "memory.stat").read_text(encoding="utf-8").splitlines())
    return min(host, int(ceiling) - used + int(stats.get("inactive_file", 0)))


def require_resources(project: Project, root: Path, device: str, gpu: GpuGuard) -> None:
    for directory in (project.artifacts_dir, root):
        if free_disk(directory) < MIN_FREE_DISK_BYTES:
            raise PreflightError(f"Insufficient free disk space at {directory}; need 10 GiB")
    if available_memory() < MIN_MEMORY_BYTES[device]:
        raise PreflightError(f"Insufficient container memory; need {MIN_MEMORY_BYTES[device] // GIB} GiB")
    if device == "gpu":
        gpu.check()

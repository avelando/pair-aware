import fcntl
import subprocess
from contextlib import contextmanager
from pathlib import Path

import torch

from pair_aware.experiments.errors import GpuError

LIMIT_BYTES = 1536 * 1024 * 1024
QUERY = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]


@contextmanager
def gpu_lock(artifacts_dir: Path):
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with (artifacts_dir / "gpu.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise GpuError("Another GPU job holds artifacts/gpu.lock") from error
        yield


def smi_used_bytes() -> int | None:
    try:
        output = subprocess.run(QUERY, capture_output=True, text=True, check=True, timeout=30).stdout
        return int(output.splitlines()[0]) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def device_used_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return total - free


def require_free(used: int) -> None:
    if used > LIMIT_BYTES:
        raise GpuError(f"Other processes use {used / 1024**3:.1f} GiB of GPU memory")


class GpuGuard:
    def __init__(self) -> None:
        self.own_overhead = 0

    def check(self) -> None:
        if not torch.cuda.is_available():
            raise GpuError("No CUDA device is available for Transformer runs")
        before = None if torch.cuda.is_initialized() else smi_used_bytes()
        if before is not None:
            require_free(before)
            self.own_overhead = max(0, device_used_bytes() - before)
            return
        require_free(device_used_bytes() - torch.cuda.memory_reserved() - self.own_overhead)

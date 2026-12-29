import gc
import resource
from contextlib import suppress
from pathlib import Path

import torch


def reset_peaks(device: torch.device) -> None:
    with suppress(OSError):
        Path("/proc/self/clear_refs").write_text("5")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    return torch.cuda.max_memory_allocated(device)


def peak_ram_bytes() -> int:
    with suppress(OSError):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

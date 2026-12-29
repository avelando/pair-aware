import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from pair_aware.experiments.hashing import file_sha256
from pair_aware.results.atomic import ensure_directory, sync_directory, write_atomic
from pair_aware.results.layout import (
    COMPLETED_FILE,
    CONFIG_FILE,
    HISTORY_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RUNTIME_FILE,
    TEMPORARY_PREFIX,
    relative_run_path,
)
from pair_aware.schema import SCORE_COLUMNS

TEXT_KEYS = {"text", "texts"}


def run_directory(root: Path, identity: dict) -> Path:
    return root / relative_run_path(identity)


def reject_text(value: object) -> None:
    if isinstance(value, dict):
        if TEXT_KEYS & {str(key).lower() for key in value}:
            raise ValueError("Text must not be written to results")
        for item in value.values():
            reject_text(item)
    if isinstance(value, (list, tuple)):
        for item in value:
            reject_text(item)


def check_predictions(predictions: pd.DataFrame) -> None:
    if sorted(predictions.columns) != sorted(SCORE_COLUMNS):
        raise ValueError(f"Predictions must have exactly the columns {SCORE_COLUMNS}")


def to_builtin(value: Any) -> object:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def encode_json(value: object) -> str:
    reject_text(value)
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=to_builtin) + "\n"


def prediction_bytes(predictions: pd.DataFrame) -> bytes:
    check_predictions(predictions)
    return predictions[list(SCORE_COLUMNS)].to_csv(index=False).encode()


def history_frame(history: list[dict] | None) -> pd.DataFrame | None:
    if not history:
        return None
    frame = pd.DataFrame(history)
    if TEXT_KEYS & {str(column).lower() for column in frame.columns}:
        raise ValueError("Text must not be written to results")
    return frame


def checksums(directory: Path) -> dict:
    files = {}
    for path in sorted(directory.iterdir()):
        if path.name != COMPLETED_FILE:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid run file: {path.name}")
            files[path.name] = {"sha256": file_sha256(path), "size": path.stat().st_size}
    return files


def write_run(
    root: Path,
    identity: dict,
    config: dict,
    metrics: dict,
    predictions: pd.DataFrame,
    history: list[dict] | None,
    runtime: dict,
) -> Path:
    target = run_directory(root, identity)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Run already exists: {target}")
    files = {
        CONFIG_FILE: encode_json({"identity": identity, "config": config}).encode(),
        METRICS_FILE: encode_json(metrics).encode(),
        RUNTIME_FILE: encode_json(runtime).encode(),
        PREDICTIONS_FILE: prediction_bytes(predictions),
    }
    frame = history_frame(history)
    if frame is not None:
        files[HISTORY_FILE] = frame.to_csv(index=False).encode()
    ensure_directory(target.parent)
    temporary = Path(tempfile.mkdtemp(prefix=f"{TEMPORARY_PREFIX}{identity['seed']}.", dir=target.parent))
    try:
        for name, content in files.items():
            write_atomic(temporary / name, content)
        marker = {"version": 1, "files": checksums(temporary)}
        write_atomic(temporary / COMPLETED_FILE, encode_json(marker).encode())
        temporary.chmod(0o755)
        temporary.rename(target)
        sync_directory(target.parent)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target

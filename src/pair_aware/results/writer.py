import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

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
    return Path(root) / relative_run_path(identity)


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


def to_builtin(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def encode_json(value: object) -> str:
    reject_text(value)
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=to_builtin) + "\n"


def history_frame(history: object) -> pd.DataFrame | None:
    if history is None or len(history) == 0:
        return None
    frame = pd.DataFrame(history)
    if TEXT_KEYS & {str(column).lower() for column in frame.columns}:
        raise ValueError("Text must not be written to results")
    return frame


def publish(temporary: Path, target: Path, overwrite: bool) -> None:
    if target.exists():
        if (target / COMPLETED_FILE).exists() and not overwrite:
            raise FileExistsError(f"Completed run already exists: {target}")
        shutil.rmtree(target)
    temporary.rename(target)


def write_run(
    root: Path,
    identity: dict,
    config: dict,
    metrics: dict,
    predictions: pd.DataFrame,
    history: object,
    runtime: dict,
    overwrite: bool = False,
) -> Path:
    target = run_directory(root, identity)
    if (target / COMPLETED_FILE).exists() and not overwrite:
        raise FileExistsError(f"Completed run already exists: {target}")
    check_predictions(predictions)
    documents = {
        CONFIG_FILE: encode_json({"identity": identity, "config": config}),
        METRICS_FILE: encode_json(metrics),
        RUNTIME_FILE: encode_json(runtime),
    }
    frame = history_frame(history)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f"{TEMPORARY_PREFIX}{identity['seed']}.", dir=target.parent))
    try:
        for name, content in documents.items():
            (temporary / name).write_text(content, encoding="utf-8")
        predictions[list(SCORE_COLUMNS)].to_csv(temporary / PREDICTIONS_FILE, index=False)
        if frame is not None:
            frame.to_csv(temporary / HISTORY_FILE, index=False)
        (temporary / COMPLETED_FILE).write_text("completed\n", encoding="utf-8")
        temporary.chmod(0o755)
        publish(temporary, target, overwrite)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target

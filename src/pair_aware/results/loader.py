import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pair_aware.results.layout import (
    COMPLETED_FILE,
    CONFIG_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RUN_DIRECTORY,
    RUNTIME_FILE,
    TEMPORARY_PREFIX,
    relative_run_path,
)


@dataclass(frozen=True)
class Run:
    path: Path
    identity: dict
    config: dict
    metrics: dict
    predictions: pd.DataFrame
    runtime: dict


def run_directories(root: Path) -> list[Path]:
    return sorted(
        path
        for path in Path(root).rglob("*seed_*")
        if path.is_dir() and (RUN_DIRECTORY.match(path.name) or path.name.startswith(TEMPORARY_PREFIX))
    )


def read_json(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return document


def read_predictions(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, dtype={"example_id": str, "pair_id": str}, keep_default_na=False, float_precision="round_trip"
    )


def read_run(root: Path, path: Path) -> Run:
    document = read_json(path / CONFIG_FILE)
    if relative_run_path(document["identity"]) != path.relative_to(root):
        raise ValueError("Identity does not match the run location")
    return Run(
        path=path,
        identity=document["identity"],
        config=document["config"],
        metrics=read_json(path / METRICS_FILE),
        predictions=read_predictions(path / PREDICTIONS_FILE),
        runtime=read_json(path / RUNTIME_FILE),
    )


def load_runs(root: Path, corpus: str | None = None) -> tuple[list[Run], list[Path]]:
    from pair_aware.results.integrity import check_marker, check_semantics

    root = Path(root)
    runs, incomplete = [], []
    for path in run_directories(root / corpus if corpus else root):
        if not RUN_DIRECTORY.match(path.name) or not (path / COMPLETED_FILE).is_file():
            incomplete.append(path)
            continue
        try:
            check_marker(path)
            run = read_run(root, path)
            check_semantics(run)
            runs.append(run)
        except (OSError, ValueError, KeyError, TypeError):
            incomplete.append(path)
    return runs, incomplete

import math
from pathlib import Path

import pandas as pd

from pair_aware.evaluation import evaluate, evaluate_subset
from pair_aware.experiments.hashing import value_sha256
from pair_aware.results.layout import (
    COMPLETED_FILE,
    CONFIG_FILE,
    FITTED,
    HISTORY_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
    RUNTIME_FILE,
)
from pair_aware.results.loader import Run, read_json
from pair_aware.results.writer import check_predictions, checksums

SUBSETS = "subsets"
THRESHOLD_PROCEDURE = "validation_macro_f1_maximum_then_nearest_zero_then_lower"
REQUIRED_FILES = {CONFIG_FILE, METRICS_FILE, PREDICTIONS_FILE, RUNTIME_FILE}


def check_marker(path: Path) -> None:
    marker_path = path / COMPLETED_FILE
    if path.is_symlink() or marker_path.is_symlink():
        raise ValueError("Run and marker must not be symlinks")
    marker = read_json(marker_path)
    files = checksums(path)
    if marker != {"version": 1, "files": files}:
        raise ValueError("Completion marker checksums or sizes differ from run files")
    if not REQUIRED_FILES <= files.keys() <= REQUIRED_FILES | {HISTORY_FILE}:
        raise ValueError("Unexpected or missing run files")


def signature(frame: pd.DataFrame) -> str:
    rows = frame.sort_values("example_id")[["example_id", "pair_id", "label"]]
    return value_sha256(list(rows.itertuples(index=False, name=None)))


def metrics_for(predictions: pd.DataFrame, threshold: float | None, subsets: dict) -> dict:
    metrics = evaluate(predictions)
    if threshold is not None:
        if not math.isfinite(threshold):
            raise ValueError("The fitted threshold must be finite")
        metrics[FITTED] = {"threshold": threshold, **evaluate(predictions, threshold)}
    if subsets:
        metrics[SUBSETS] = {}
        for name, ids in subsets.items():
            instance = evaluate_subset(predictions, ids)
            if threshold is not None:
                instance[FITTED] = {"threshold": threshold, **evaluate_subset(predictions, ids, threshold)}
            metrics[SUBSETS][name] = instance
    return metrics


def compare_metrics(stored: dict, expected: dict, prefix: str = "") -> list[str]:
    problems = [f"{prefix}{name} differs in presence" for name in sorted(set(stored) ^ set(expected))]
    for name in sorted(stored.keys() & expected.keys()):
        old, new = stored[name], expected[name]
        if isinstance(old, dict) and isinstance(new, dict):
            problems.extend(compare_metrics(old, new, f"{prefix}{name}."))
        elif (
            type(old) not in (int, float)
            or not isinstance(new, (int, float))
            or not math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-9)
        ):
            problems.append(f"{prefix}{name} differs from the recomputed value")
    return problems


def check_semantics(run: Run, expected_signature: str | None = None) -> None:
    check_predictions(run.predictions)
    if run.predictions[["example_id", "pair_id"]].eq("").any().any():
        raise ValueError("Prediction identifiers must be nonempty")
    recorded = run.config.get("evaluation_ids_sha256")
    if (recorded is not None and recorded != signature(run.predictions)) or (
        expected_signature is not None and expected_signature != signature(run.predictions)
    ):
        raise ValueError("Prediction ids, pairs or labels differ from the expected evaluation set")
    threshold = run.metrics[FITTED]["threshold"] if FITTED in run.metrics else None
    if run.config.get("mode") == "official" and (
        threshold is None or run.config.get("threshold") != {"procedure": THRESHOLD_PROCEDURE, "value": threshold}
    ):
        raise ValueError("Missing or inconsistent official fitted threshold")
    expected = metrics_for(run.predictions, threshold, run.config.get("evaluation_subsets", {}))
    problems = compare_metrics(run.metrics, expected)
    if problems:
        raise ValueError("; ".join(problems))

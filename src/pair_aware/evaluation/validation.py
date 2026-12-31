import numpy as np
import pandas as pd

from pair_aware.schema import NEGATIVE, POSITIVE, SCORE_COLUMNS


def validate_predictions(predictions: pd.DataFrame) -> None:
    check_columns(predictions)
    check_identifiers(predictions)
    check_values(predictions)
    check_pairs(predictions)


def check_columns(predictions: pd.DataFrame) -> None:
    missing = [name for name in SCORE_COLUMNS if name not in predictions.columns]
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")
    if predictions.empty:
        raise ValueError("Predictions are empty")


def check_identifiers(predictions: pd.DataFrame) -> None:
    if predictions[["example_id", "pair_id"]].isna().any().any():
        raise ValueError("Identifiers must not be missing")
    if predictions["example_id"].duplicated().any():
        raise ValueError("example_id values must be unique")


def check_values(predictions: pd.DataFrame) -> None:
    if not predictions["label"].isin([NEGATIVE, POSITIVE]).all():
        raise ValueError("Labels must be 0 or 1")
    if not np.isfinite(predictions["score"].to_numpy(dtype=float)).all():
        raise ValueError("Scores must be finite")
    probability = predictions["probability"].to_numpy(dtype=float)
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Probabilities must lie in [0, 1]")


def unpaired(predictions: pd.DataFrame) -> bool:
    return bool((predictions["pair_id"] == predictions["example_id"]).all())


def check_pairs(predictions: pd.DataFrame) -> None:
    labels = predictions.groupby("pair_id")["label"].agg(["size", "sum"])
    invalid = labels[(labels["size"] != 2) | (labels["sum"] != 1)]
    if not invalid.empty:
        raise ValueError(f"Pairs without exactly one positive and one negative: {list(invalid.index[:5])}")

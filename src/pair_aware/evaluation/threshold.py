import numpy as np
import pandas as pd

from pair_aware.evaluation.validation import validate_predictions

TOLERANCE = 1e-12


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    values = np.unique(scores)
    lower, upper = values[:-1], values[1:]
    midpoints = lower + (upper - lower) / 2
    midpoints = np.where(midpoints < upper, midpoints, lower)
    return np.concatenate(
        [[values[0] - max(1.0, abs(values[0]) * 1e-9)], midpoints, [values[-1] + max(1.0, abs(values[-1]) * 1e-9)]]
    )


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0)


def macro_f1_by_threshold(labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    positives = np.sort(scores[labels == 1])
    negatives = np.sort(scores[labels == 0])
    tp = len(positives) - np.searchsorted(positives, thresholds, side="right")
    fp = len(negatives) - np.searchsorted(negatives, thresholds, side="right")
    fn = len(positives) - tp
    tn = len(negatives) - fp
    return (ratio(2 * tp, 2 * tp + fp + fn) + ratio(2 * tn, 2 * tn + fn + fp)) / 2


def select_threshold(thresholds: np.ndarray, values: np.ndarray) -> float:
    best = thresholds[values >= values.max() - TOLERANCE]
    return float(min(best, key=lambda value: (abs(value), value)))


def fit_threshold(predictions: pd.DataFrame) -> float:
    validate_predictions(predictions)
    labels = predictions["label"].to_numpy(dtype=int)
    scores = predictions["score"].to_numpy(dtype=float)
    thresholds = candidate_thresholds(scores)
    return select_threshold(thresholds, macro_f1_by_threshold(labels, scores, thresholds))

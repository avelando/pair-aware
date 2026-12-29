from math import fsum, sqrt

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from pair_aware.schema import NEGATIVE, POSITIVE

CLASSES = [NEGATIVE, POSITIVE]


def class_metrics(labels: np.ndarray, decisions: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(labels, decisions, labels=CLASSES, zero_division=0)
    result = {}
    for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
        result[f"{name}_macro"] = float(values.mean())
        result[f"{name}_negative"] = float(values[NEGATIVE])
        result[f"{name}_positive"] = float(values[POSITIVE])
    return result


def confusion_counts(labels: np.ndarray, decisions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=CLASSES).ravel()
    return {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def instance_metrics(labels: np.ndarray, scores: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    if np.isnan(threshold):
        raise ValueError("Threshold must not be NaN")
    decisions = (scores > threshold).astype(int)
    counts = confusion_counts(labels, decisions)
    tp, tn, fp, fn = (counts[key] for key in ("tp", "tn", "fp", "fn"))
    actual = (tn + fp, tp + fn)
    recalls = [correct / total for correct, total in zip((tn, tp), actual) if total]
    mcc_denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    result = {
        "accuracy": (tp + tn) / len(labels),
        **class_metrics(labels, decisions),
        "balanced_accuracy": sum(recalls) / len(recalls),
        "mcc": (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0.0,
        "brier_score": fsum((probability - labels) ** 2) / len(labels),
        **counts,
    }
    if all(actual):
        result["roc_auc"] = float(roc_auc_score(labels, scores))
    return result

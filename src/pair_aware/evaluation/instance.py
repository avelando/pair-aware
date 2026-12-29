import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from pair_aware.schema import NEGATIVE, POSITIVE

CLASSES = [NEGATIVE, POSITIVE]


def class_metrics(labels: np.ndarray, decisions: np.ndarray) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, decisions, labels=CLASSES, zero_division=0
    )
    result = {}
    for name, values in (("precision", precision), ("recall", recall), ("f1", f1)):
        result[f"{name}_macro"] = float(values.mean())
        result[f"{name}_negative"] = float(values[NEGATIVE])
        result[f"{name}_positive"] = float(values[POSITIVE])
    return result


def confusion_counts(labels: np.ndarray, decisions: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=CLASSES).ravel()
    return {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def instance_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    decisions = (scores > threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, decisions)),
        **class_metrics(labels, decisions),
        "balanced_accuracy": float(balanced_accuracy_score(labels, decisions)),
        "mcc": float(matthews_corrcoef(labels, decisions)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        **confusion_counts(labels, decisions),
    }

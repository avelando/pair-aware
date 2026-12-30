from dataclasses import dataclass

import numpy as np
import pandas as pd

from pair_aware.schema import NEGATIVE, POSITIVE

THRESHOLD_METRICS = ("f1_macro", "mcc", "accuracy", "balanced_accuracy")
METRICS = (*THRESHOLD_METRICS, "roc_auc", "pairwise_accuracy", "pair_exact_match", "fitted_f1_macro")
TN, FP, FN, TP = range(4)


@dataclass(frozen=True)
class Design:
    example_ids: pd.Index
    groups: np.ndarray
    weights: np.ndarray

    @property
    def group_count(self) -> int:
        return self.weights.shape[1]


def build_design(groups: pd.Series, draws: int, seed: int) -> Design:
    codes, names = pd.factorize(groups, sort=True)
    generator = np.random.default_rng(seed)
    sampled = generator.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)
    weights = np.vstack([np.ones((1, len(names))), sampled])
    return Design(pd.Index(groups.index), codes, weights)


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def group_counts(labels: np.ndarray, decisions: np.ndarray, groups: np.ndarray, size: int) -> np.ndarray:
    counts = np.zeros((size, 4))
    np.add.at(counts, (groups, 2 * labels + decisions), 1)
    return counts


def macro_f1(counts: np.ndarray) -> np.ndarray:
    tn, fp, fn, tp = (counts[..., index] for index in (TN, FP, FN, TP))
    return (ratio(2 * tp, 2 * tp + fp + fn) + ratio(2 * tn, 2 * tn + fn + fp)) / 2


def count_metrics(counts: np.ndarray) -> dict[str, np.ndarray]:
    tn, fp, fn, tp = (counts[..., index] for index in (TN, FP, FN, TP))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "f1_macro": macro_f1(counts),
        "mcc": ratio(tp * tn - fp * fn, denominator),
        "accuracy": ratio(tp + tn, counts.sum(axis=-1)),
        "balanced_accuracy": (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2,
    }


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind="stable")
    ordered, positive = scores[order], labels[order] == POSITIVE
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    selected = weights[:, order]
    wins = np.add.reduceat(selected * positive, starts, axis=1)
    losses = np.add.reduceat(selected * ~positive, starts, axis=1)
    below = np.cumsum(losses, axis=1) - losses
    return ratio((wins * (below + losses / 2)).sum(axis=1), wins.sum(axis=1) * losses.sum(axis=1))


def pair_outcomes(predictions: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    frame = predictions.assign(group=groups).set_index("pair_id")[["label", "score", "group"]]
    positive = frame[frame["label"] == POSITIVE]
    negative = frame[frame["label"] == NEGATIVE]
    table = positive.join(negative, lsuffix="_positive", rsuffix="_negative", how="inner")
    if len(table) != len(positive) or len(table) != len(negative):
        raise ValueError("Expected complete pairs")
    if (table["group_positive"] != table["group_negative"]).any():
        raise ValueError("Members of a pair belong to different groups")
    return pd.DataFrame(
        {
            "group": table["group_positive"].to_numpy(),
            "ordered": (table["score_positive"] > table["score_negative"]).to_numpy(),
            "exact": ((table["score_positive"] > 0) & ~(table["score_negative"] > 0)).to_numpy(),
        }
    )


def run_metrics(predictions: pd.DataFrame, design: Design, threshold: float | None) -> dict[str, np.ndarray]:
    if not predictions["example_id"].is_unique or set(predictions["example_id"]) != set(design.example_ids):
        raise ValueError("Predictions and design describe different examples")
    aligned = predictions.set_index("example_id").loc[design.example_ids].reset_index()
    labels, scores = aligned["label"].to_numpy(dtype=int), aligned["score"].to_numpy(dtype=float)
    size = design.group_count
    counts = group_counts(labels, (scores > 0).astype(int), design.groups, size)
    result = count_metrics(design.weights @ counts)
    result["roc_auc"] = weighted_auc(labels, scores, design.weights[:, design.groups])
    if aligned["pair_id"].value_counts().eq(2).all():
        pairs = pair_outcomes(aligned, design.groups)
        totals = np.bincount(pairs["group"], minlength=size)
        for name, column in (("pairwise_accuracy", "ordered"), ("pair_exact_match", "exact")):
            successes = np.bincount(pairs["group"], weights=pairs[column], minlength=size)
            result[name] = ratio(design.weights @ successes, design.weights @ totals)
    if threshold is not None:
        fitted = group_counts(labels, (scores > threshold).astype(int), design.groups, size)
        result["fitted_f1_macro"] = macro_f1(design.weights @ fitted)
    return result


def decision_counts(predictions: pd.DataFrame, design: Design) -> np.ndarray:
    aligned = predictions.set_index("example_id").loc[design.example_ids]
    decisions = (aligned["score"].to_numpy(dtype=float) > 0).astype(int)
    return group_counts(aligned["label"].to_numpy(dtype=int), decisions, design.groups, design.group_count)

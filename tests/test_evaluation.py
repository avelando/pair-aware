import math

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as reference

from pair_aware.evaluation import evaluate, evaluate_subset, fit_threshold


def frame(pairs):
    rows = []
    for index, (positive, negative) in enumerate(pairs):
        for suffix, label, score in (("p", 1, positive), ("n", 0, negative)):
            rows.append((f"{index}{suffix}", str(index), label, score, 1 / (1 + math.exp(-score))))
    return pd.DataFrame(rows, columns=["example_id", "pair_id", "label", "score", "probability"])


def test_hand_computed_values_with_ties_and_zeros():
    data = frame([(2.0, -1.0), (0.0, 0.0), (-1.0, 1.0), (3.0, 1.0)])
    data["probability"] = [0.75, 0.25, 0.5, 0.5, 0.25, 0.75, 1.0, 0.75]
    result = evaluate(data)
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (2, 2, 2, 2)
    assert result["accuracy"] == 0.5
    assert result["f1_macro"] == 0.5
    assert result["mcc"] == 0.0
    assert result["pairwise_accuracy"] == 0.5
    assert result["pairwise_accuracy_half_ties"] == 0.625
    assert result["pair_ties"] == 1
    assert result["pair_exact_match"] == 0.25
    assert result["score_margin_mean"] == 0.75
    assert result["score_margin_median"] == 1.0
    assert result["score_margin_std"] == pytest.approx(np.std([3, 0, -2, 2], ddof=1))
    assert result["probability_margin_mean"] == 0.0625
    assert result["probability_margin_median"] == 0.125
    assert result["probability_margin_std"] == pytest.approx(math.sqrt(35 / 192))
    assert result["brier_score"] == 2.3125 / 8
    assert (result["n_examples"], result["n_pairs"]) == (8, 4)
    assert evaluate(data.sample(frac=1, random_state=1)) == result


def test_one_class_predictions():
    result = evaluate(frame([(-1.0, -2.0), (-3.0, -4.0)]))
    assert result["precision_positive"] == 0.0
    assert result["f1_positive"] == 0.0
    assert result["f1_negative"] == pytest.approx(2 / 3)
    assert result["f1_macro"] == pytest.approx(1 / 3)
    assert result["mcc"] == 0.0
    assert result["balanced_accuracy"] == 0.5
    assert result["pairwise_accuracy"] == 1.0


def test_ranking_metrics_ignore_threshold():
    data = frame([(2.0, -1.0), (0.0, 0.5)])
    first, second = evaluate(data), evaluate(data, 10.0)
    for name in ("pairwise_accuracy", "pairwise_accuracy_half_ties", "roc_auc", "score_margin_mean"):
        assert first[name] == second[name]
    assert first["pair_exact_match"] != second["pair_exact_match"]


def test_agreement_with_scikit_learn():
    generator = np.random.default_rng(0)
    data = frame(np.round(generator.normal(size=(60, 2)), 1) + [0.4, 0.0])
    decisions = (data["score"] > 0).astype(int)
    result = evaluate(data)
    assert result["f1_macro"] == pytest.approx(reference.f1_score(data["label"], decisions, average="macro"))
    assert result["precision_macro"] == pytest.approx(
        reference.precision_score(data["label"], decisions, average="macro")
    )
    assert result["mcc"] == pytest.approx(reference.matthews_corrcoef(data["label"], decisions))
    assert result["roc_auc"] == pytest.approx(reference.roc_auc_score(data["label"], data["score"]))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda data: data.assign(score=[np.nan, *data["score"][1:]]),
        lambda data: data.assign(score=[np.inf, *data["score"][1:]]),
        lambda data: data.assign(probability=[np.nan, *data["probability"][1:]]),
        lambda data: data.assign(probability=[1.01, *data["probability"][1:]]),
        lambda data: data.assign(example_id="same"),
        lambda data: data.assign(label=1),
        lambda data: data.iloc[1:],
        lambda data: data.assign(pair_id="one"),
        lambda data: data.drop(columns="probability"),
        lambda data: data.iloc[:0],
    ],
)
def test_invalid_input(corrupt):
    with pytest.raises(ValueError):
        evaluate(corrupt(frame([(1.0, -1.0), (2.0, -2.0)])))


def test_threshold_maximizes_macro_f1():
    data = frame([(3.0, 1.0), (4.0, 2.0)])
    assert fit_threshold(data) == 2.5
    assert evaluate(data, fit_threshold(data))["f1_macro"] == 1.0


def test_threshold_tie_prefers_closest_to_zero_then_smaller():
    assert fit_threshold(frame([(1.0, -1.0)])) == 0.0
    data = frame([(2.0, 1.0), (-1.0, -2.0)])
    assert fit_threshold(data) == -1.5
    constant = frame([(5.0, 5.0)])
    assert fit_threshold(constant) == 4.0


def test_threshold_matches_exhaustive_search():
    generator = np.random.default_rng(1)
    data = frame(np.round(generator.normal(size=(30, 2)), 1))
    values = np.unique(data["score"])
    best = max(evaluate(data, value)["f1_macro"] for value in [values[0] - 1, *values])
    assert evaluate(data, fit_threshold(data))["f1_macro"] == pytest.approx(best)


def test_subset_with_only_one_class():
    data = frame([(2.0, -1.0), (0.0, 0.0), (-1.0, 1.0)])
    data["probability"] = [0.75, 0.25, 0.5, 0.5, 0.25, 0.75]
    result = evaluate_subset(data, ["1p", "0p"])
    assert result == {
        "accuracy": 0.5,
        "balanced_accuracy": 0.5,
        "mcc": 0.0,
        "precision_macro": 0.5,
        "precision_positive": 1.0,
        "precision_negative": 0.0,
        "recall_macro": 0.25,
        "recall_positive": 0.5,
        "recall_negative": 0.0,
        "f1_macro": pytest.approx(1 / 3),
        "f1_positive": pytest.approx(2 / 3),
        "f1_negative": 0.0,
        "brier_score": (0.25**2 + 0.5**2) / 2,
        "tp": 1,
        "tn": 0,
        "fp": 0,
        "fn": 1,
        "n_examples": 2,
    }
    all_positive = evaluate_subset(data, ["1p", "0p"], threshold=-1)
    assert all_positive["mcc"] == 0.0
    assert all_positive["balanced_accuracy"] == 1.0


def test_subset_with_both_classes_and_incomplete_pairs():
    data = frame([(2.0, -1.0), (0.0, 0.0)])
    ids = ["0p", "1n"]
    subset = data[data["example_id"].isin(ids)]
    result = evaluate_subset(data, ids, 2.0)
    assert result == evaluate_subset(subset, reversed(ids), 2.0)
    assert result["roc_auc"] == 1.0
    assert result["accuracy"] == 0.5
    assert result["fn"] == result["tn"] == 1
    assert "n_pairs" not in result


def test_unknown_ids_empty_subset_and_nan_threshold_are_errors():
    data = frame([(1.0, -1.0)])
    with pytest.raises(ValueError, match="Unknown example ids"):
        evaluate_subset(data, ["0p", "unknown"])
    with pytest.raises(ValueError, match="subset is empty"):
        evaluate_subset(data, [])
    with pytest.raises(ValueError, match="Threshold must not be NaN"):
        evaluate(data, np.nan)


def test_threshold_keeps_equal_scores_in_the_same_class():
    data = frame([(2.0, 1.0), (1.0, -2.0), (4.0, -4.0)])
    threshold = fit_threshold(data)
    assert threshold == -0.5
    assert fit_threshold(data.sample(frac=1, random_state=2)) == threshold
    result = evaluate(data, threshold)
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (3, 2, 1, 0)

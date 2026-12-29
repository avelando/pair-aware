import pandas as pd

from pair_aware.evaluation.instance import instance_metrics
from pair_aware.evaluation.pairs import exact_match, margin_metrics, pair_table, ranking_metrics
from pair_aware.evaluation.validation import validate_predictions


def evaluate(predictions: pd.DataFrame, threshold: float = 0.0) -> dict:
    validate_predictions(predictions)
    labels = predictions["label"].to_numpy(dtype=int)
    scores = predictions["score"].to_numpy(dtype=float)
    table = pair_table(predictions)
    return {
        **instance_metrics(labels, scores, threshold),
        **ranking_metrics(table),
        "pair_exact_match": exact_match(table, threshold),
        **margin_metrics(table),
        "n_examples": int(len(predictions)),
        "n_pairs": int(len(table)),
    }

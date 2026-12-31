from collections.abc import Iterable

import pandas as pd

from pair_aware.evaluation.instance import instance_metrics
from pair_aware.evaluation.pairs import exact_match, margin_metrics, pair_table, ranking_metrics
from pair_aware.evaluation.validation import check_columns, check_identifiers, check_pairs, check_values, unpaired


def evaluate_instances(predictions: pd.DataFrame, threshold: float) -> dict:
    return {
        **instance_metrics(
            predictions["label"].to_numpy(dtype=int),
            predictions["score"].to_numpy(dtype=float),
            predictions["probability"].to_numpy(dtype=float),
            threshold,
        ),
        "n_examples": len(predictions),
    }


def evaluate(predictions: pd.DataFrame, threshold: float = 0.0) -> dict:
    check_columns(predictions)
    check_identifiers(predictions)
    check_values(predictions)
    if unpaired(predictions):
        return evaluate_instances(predictions, threshold)
    check_pairs(predictions)
    table = pair_table(predictions)
    return {
        **evaluate_instances(predictions, threshold),
        **ranking_metrics(table),
        "pair_exact_match": exact_match(table, threshold),
        **margin_metrics(table),
        "n_pairs": len(table),
    }


def evaluate_subset(predictions: pd.DataFrame, example_ids: Iterable[str], threshold: float = 0.0) -> dict:
    check_columns(predictions)
    check_identifiers(predictions)
    ids = pd.Index(list(example_ids))
    if ids.empty:
        raise ValueError("Example id subset is empty")
    unknown = ids.difference(pd.Index(predictions["example_id"]), sort=False)
    if not unknown.empty:
        raise ValueError(f"Unknown example ids: {list(unknown[:5])}")
    subset = predictions[predictions["example_id"].isin(ids)]
    check_values(subset)
    return evaluate_instances(subset, threshold)

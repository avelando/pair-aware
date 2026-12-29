import numpy as np
import pandas as pd

from pair_aware.schema import NEGATIVE, POSITIVE


def pair_table(predictions: pd.DataFrame) -> pd.DataFrame:
    indexed = predictions.set_index("pair_id")[["label", "score", "probability"]]
    positive = indexed[indexed["label"] == POSITIVE].sort_index()
    negative = indexed[indexed["label"] == NEGATIVE].sort_index()
    return positive.join(negative, lsuffix="_positive", rsuffix="_negative")


def ranking_metrics(table: pd.DataFrame) -> dict:
    positive = table["score_positive"].to_numpy(dtype=float)
    negative = table["score_negative"].to_numpy(dtype=float)
    wins = positive > negative
    ties = positive == negative
    return {
        "pairwise_accuracy": float(np.mean(wins)),
        "pairwise_accuracy_half_ties": float(np.mean(wins + 0.5 * ties)),
        "pair_ties": int(ties.sum()),
    }


def exact_match(table: pd.DataFrame, threshold: float) -> float:
    both = (table["score_positive"] > threshold) & ~(table["score_negative"] > threshold)
    return float(both.mean())


def margin_metrics(table: pd.DataFrame) -> dict:
    margin = table["score_positive"].astype(float) - table["score_negative"].astype(float)
    probability = table["probability_positive"].astype(float) - table["probability_negative"].astype(float)
    return {
        "score_margin_mean": float(margin.mean()),
        "score_margin_median": float(margin.median()),
        "score_margin_std": float(margin.std(ddof=1)) if len(margin) > 1 else 0.0,
        "probability_margin_mean": float(probability.mean()),
        "probability_margin_median": float(probability.median()),
        "probability_margin_std": float(probability.std(ddof=1)) if len(probability) > 1 else 0.0,
    }

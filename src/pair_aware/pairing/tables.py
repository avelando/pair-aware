import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pair_aware.schema import NEGATIVE, POSITIVE, require_split

PAIR_STRATEGIES = ("random", "similarity", "real")
PAIR_COLUMNS = ("positive_id", "negative_id")


def build_pairs(
    train: pd.DataFrame,
    strategy: str,
    seed: int,
    similarity: np.ndarray | None = None,
) -> pd.DataFrame:
    if strategy not in PAIR_STRATEGIES:
        raise ValueError(f"Unknown pairing strategy: {strategy}")
    positives, negatives = split_by_label(train)
    if strategy == "real":
        return _real_pairs(positives, negatives)
    if strategy == "random":
        order = _random_matching(positives, negatives, seed)
        return _pair_table(positives, negatives, order)
    return _similarity_pairs(positives, negatives, similarity)


def split_by_label(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_frame(train)
    ordered = train.sort_values("example_id", kind="stable")
    positives = ordered[ordered["label"] == POSITIVE].reset_index(drop=True)
    negatives = ordered[ordered["label"] == NEGATIVE].reset_index(drop=True)
    return positives, negatives


def similarity_diagnostics(
    train: pd.DataFrame, pairs: pd.DataFrame, similarity: np.ndarray
) -> dict[str, float]:
    positives, negatives = split_by_label(train)
    _validate_similarity(similarity, len(positives))
    rows = _positions(positives["example_id"], pairs["positive_id"])
    columns = _positions(negatives["example_id"], pairs["negative_id"])
    partners = _partner_columns(positives, negatives)
    real = similarity[np.arange(len(partners)), partners]
    return {
        "mean_similarity_chosen": float(similarity[rows, columns].mean(dtype=np.float64)),
        "mean_similarity_real": float(real.mean(dtype=np.float64)),
        "nearest_is_real_share": float(np.mean(real >= similarity.max(axis=1))),
    }


def _validate_frame(train: pd.DataFrame) -> None:
    if train.empty:
        raise ValueError("Training frame is empty")
    require_split(train, "train")
    if train["example_id"].duplicated().any():
        raise ValueError("Duplicated example_id in training frame")
    counts = train.groupby("pair_id")["label"].agg(["size", "sum"])
    if not ((counts["size"] == 2) & (counts["sum"] == 1)).all():
        raise ValueError("Every pair_id needs exactly one positive and one negative")
    if not train["label"].isin((NEGATIVE, POSITIVE)).all():
        raise ValueError("Labels must be 0 or 1")
    if (train.groupby("pair_id")["group_id"].nunique() != 1).any():
        raise ValueError("Both members of a pair must share group_id")


def _positions(universe: pd.Series, values: pd.Series) -> np.ndarray:
    positions = pd.Index(universe).get_indexer(values)
    if (positions < 0).any():
        raise ValueError("Pair table references unknown example ids")
    return positions


def _partner_columns(positives: pd.DataFrame, negatives: pd.DataFrame) -> np.ndarray:
    return pd.Index(negatives["pair_id"]).get_indexer(positives["pair_id"])


def _pair_table(
    positives: pd.DataFrame, negatives: pd.DataFrame, order: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "positive_id": positives["example_id"].to_numpy(),
            "negative_id": negatives["example_id"].to_numpy()[order],
        },
        columns=list(PAIR_COLUMNS),
    )


def _real_pairs(positives: pd.DataFrame, negatives: pd.DataFrame) -> pd.DataFrame:
    return _pair_table(positives, negatives, _partner_columns(positives, negatives))


def _group_codes(
    positives: pd.DataFrame, negatives: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    codes, _ = pd.factorize(pd.concat([positives["group_id"], negatives["group_id"]]))
    return codes[: len(positives)], codes[len(positives) :]


def _require_feasible(positive_groups: np.ndarray) -> None:
    largest = int(np.bincount(positive_groups).max())
    if 2 * largest > len(positive_groups):
        raise ValueError(
            "No pairing across groups exists: one group_id holds "
            f"{largest} of {len(positive_groups)} pairs, more than half"
        )


def _random_matching(
    positives: pd.DataFrame, negatives: pd.DataFrame, seed: int
) -> np.ndarray:
    positive_groups, negative_groups = _group_codes(positives, negatives)
    _require_feasible(positive_groups)
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(negatives))
    conflicts = np.flatnonzero(positive_groups == negative_groups[order])
    for index in generator.permutation(conflicts):
        _repair(order, index, positive_groups, negative_groups, generator)
    return order


def _repair(
    order: np.ndarray,
    index: int,
    positive_groups: np.ndarray,
    negative_groups: np.ndarray,
    generator: np.random.Generator,
) -> None:
    group = positive_groups[index]
    if negative_groups[order[index]] != group:
        return
    allowed = (positive_groups != group) & (negative_groups[order] != group)
    other = generator.choice(np.flatnonzero(allowed))
    order[index], order[other] = order[other], order[index]


def _validate_similarity(similarity: np.ndarray | None, size: int) -> None:
    if similarity is None:
        raise ValueError("The similarity strategy requires a similarity matrix")
    if similarity.shape != (size, size):
        raise ValueError(f"Similarity must have shape {(size, size)}")
    if not np.isfinite(similarity).all():
        raise ValueError("Similarity contains non-finite values")


def _assignment_cost(
    positives: pd.DataFrame, negatives: pd.DataFrame, similarity: np.ndarray
) -> np.ndarray:
    positive_groups, negative_groups = _group_codes(positives, negatives)
    _require_feasible(positive_groups)
    cost = np.negative(similarity, dtype=np.float32)
    for row, group in enumerate(positive_groups):
        cost[row, negative_groups == group] = np.inf
    return cost


def _similarity_pairs(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    similarity: np.ndarray | None,
) -> pd.DataFrame:
    _validate_similarity(similarity, len(positives))
    cost = _assignment_cost(positives, negatives, similarity)
    _, order = linear_sum_assignment(cost)
    del cost
    pairs = _pair_table(positives, negatives, order)
    frame = pd.concat([positives, negatives], ignore_index=True)
    pairs.attrs["diagnostics"] = similarity_diagnostics(frame, pairs, similarity)
    return pairs

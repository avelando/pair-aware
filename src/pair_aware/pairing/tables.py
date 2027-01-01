import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

from pair_aware.analysis.pair_values import words
from pair_aware.schema import NEGATIVE, POSITIVE, require_split

PAIR_STRATEGIES = ("random", "random_dynamic", "similarity", "dissimilarity", "matched", "real")
PAIR_COLUMNS = ("positive_id", "negative_id")
DYNAMIC_PAIRING_STREAM = 2
MATCHING_WEIGHTS = (4.0, 2.0, 1.0)
SMALLEST_SCALE = 1e-3


def build_pairs(
    train: pd.DataFrame,
    strategy: str,
    seed: int,
    similarity: np.ndarray | None = None,
) -> pd.DataFrame:
    if strategy not in PAIR_STRATEGIES or strategy == "random_dynamic":
        raise ValueError(f"Expected a static pairing strategy, got {strategy}")
    positives, negatives = split_by_label(train)
    if strategy == "real":
        return _pair_table(positives, negatives, _partner_columns(positives, negatives))
    if strategy == "random":
        groups = _group_codes(positives, negatives)
        order = _random_matching(*groups, np.random.default_rng(seed))
        return _pair_table(positives, negatives, order)
    similarity = _validate_similarity(similarity, len(positives))
    if strategy == "matched":
        cost = _assignment_cost(positives, negatives, _distance_to_originals(positives, negatives, similarity), False)
    else:
        cost = _assignment_cost(positives, negatives, similarity, strategy == "similarity")
    _, order = linear_sum_assignment(cost)
    return _pair_table(positives, negatives, order)


def build_epoch_pairs(train: pd.DataFrame, seed: int, epochs: int) -> list[pd.DataFrame]:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    positives, negatives = split_by_label(train)
    groups = _group_codes(positives, negatives)
    return [
        _pair_table(
            positives,
            negatives,
            _random_matching(*groups, np.random.default_rng([seed, DYNAMIC_PAIRING_STREAM, epoch])),
        )
        for epoch in range(epochs)
    ]


def split_by_label(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_frame(train)
    ordered = train.sort_values("example_id", kind="stable")
    positives = ordered[ordered["label"] == POSITIVE].reset_index(drop=True)
    negatives = ordered[ordered["label"] == NEGATIVE].reset_index(drop=True)
    return positives, negatives


def _validate_frame(train: pd.DataFrame) -> None:
    if train.empty:
        raise ValueError("Training frame is empty")
    if "split" not in train.columns:
        raise ValueError("Expected only train examples")
    require_split(train, "train")
    if train["example_id"].duplicated().any():
        raise ValueError("Duplicated example_id in training frame")
    if train[["example_id", "pair_id", "group_id"]].isna().any().any():
        raise ValueError("Training ids must be present")
    counts = train.groupby("pair_id")["label"].agg(["size", "sum"])
    if not ((counts["size"] == 2) & (counts["sum"] == 1)).all():
        raise ValueError("Every pair_id needs exactly one positive and one negative")
    if not train["label"].isin((NEGATIVE, POSITIVE)).all():
        raise ValueError("Labels must be 0 or 1")
    if (train.groupby("pair_id")["group_id"].nunique() != 1).any():
        raise ValueError("Both members of a pair must share group_id")


def _partner_columns(positives: pd.DataFrame, negatives: pd.DataFrame) -> np.ndarray:
    return pd.Index(negatives["pair_id"]).get_indexer(positives["pair_id"])


def _pair_table(positives: pd.DataFrame, negatives: pd.DataFrame, order: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "positive_id": positives["example_id"].to_numpy(),
            "negative_id": negatives["example_id"].to_numpy()[order],
        },
        columns=list(PAIR_COLUMNS),
    )


def _group_codes(positives: pd.DataFrame, negatives: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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
    positive_groups: np.ndarray, negative_groups: np.ndarray, generator: np.random.Generator
) -> np.ndarray:
    _require_feasible(positive_groups)
    order = generator.permutation(len(negative_groups))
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


def _validate_similarity(similarity: np.ndarray | None, size: int) -> np.ndarray:
    if similarity is None:
        raise ValueError("Assignment requires a similarity matrix")
    if similarity.shape != (size, size):
        raise ValueError(f"Similarity must have shape {(size, size)}")
    if not np.isfinite(similarity).all():
        raise ValueError("Similarity contains non-finite values")
    return similarity


def _assignment_cost(
    positives: pd.DataFrame, negatives: pd.DataFrame, similarity: np.ndarray, maximize: bool
) -> np.ndarray:
    positive_groups, negative_groups = _group_codes(positives, negatives)
    _require_feasible(positive_groups)
    cost = similarity.astype(np.result_type(similarity.dtype, np.float32))
    if maximize:
        np.negative(cost, out=cost)
    for row, group in enumerate(positive_groups):
        cost[row, negative_groups == group] = np.inf
    return cost


def word_overlap(left: list[list[str]], right: list[list[str]]) -> np.ndarray:
    vocabulary: dict[str, int] = {}

    def presence(texts: list[list[str]]) -> csr_matrix:
        entries = [
            (row, vocabulary.setdefault(word, len(vocabulary))) for row, text in enumerate(texts) for word in set(text)
        ]
        rows, columns = zip(*entries)
        return csr_matrix((np.ones(len(entries), np.float32), (rows, columns)), (len(texts), len(vocabulary) + 1))

    first, second = presence(left), presence(right)
    size = max(first.shape[1], second.shape[1])
    for matrix in (first, second):
        matrix.resize(matrix.shape[0], size)
    common = (first @ second.T).toarray()
    sizes = (np.asarray(matrix.sum(axis=1)).ravel() for matrix in (first, second))
    return common / np.maximum(np.add.outer(*sizes) - common, 1)


def _distance_to_originals(positives: pd.DataFrame, negatives: pd.DataFrame, similarity: np.ndarray) -> np.ndarray:
    left, right = ([words(text) for text in side["text"]] for side in (positives, negatives))
    sizes = [np.array([max(len(text), 1) for text in side], dtype=np.float32) for side in (left, right)]
    lengths = np.abs(np.subtract.outer(*sizes)) / np.maximum.outer(*sizes)
    partners = _partner_columns(positives, negatives)
    distance = np.zeros(similarity.shape, dtype=np.float32)
    for weight, values in zip(MATCHING_WEIGHTS, (similarity, word_overlap(left, right), lengths)):
        original = values[np.arange(len(values)), partners]
        distance += weight * np.abs(values - original[:, None]) / max(float(original.std()), SMALLEST_SCALE)
    return distance

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix

from pair_aware.schema import NEGATIVE, POSITIVE


def pair_positions(train: pd.DataFrame, pairs: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    if pairs is None or len(pairs) == 0:
        raise ValueError("Pairwise baselines need a non-empty pairs table")
    index = pd.Index(train["example_id"])
    positions = []
    for column, label in (("positive_id", POSITIVE), ("negative_id", NEGATIVE)):
        found = index.get_indexer(pairs[column])
        if (found < 0).any():
            raise ValueError(f"{column} refers to examples outside the training data")
        if (train["label"].to_numpy()[found] != label).any():
            raise ValueError(f"{column} refers to examples with the wrong label")
        positions.append(found)
    order = np.argsort(positions[0])
    if sorted(np.concatenate(positions).tolist()) != list(range(len(train))):
        raise ValueError("Pairs must use every training text exactly once")
    return positions[0][order], positions[1][order]


def mirrored_differences(
    features: csr_matrix, positive: np.ndarray, negative: np.ndarray
) -> tuple[csr_matrix, np.ndarray]:
    difference = features[positive] - features[negative]
    matrix = sparse.vstack([difference, -difference]).tocsr()
    targets = np.concatenate([np.ones(len(positive)), -np.ones(len(positive))])
    return matrix, targets

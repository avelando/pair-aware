import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from pair_aware.schema import NEGATIVE, POSITIVE


def pair_positions(train: pd.DataFrame, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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
    if sorted(np.concatenate(positions).tolist()) != list(range(len(train))):
        raise ValueError("Pairs must use every training text exactly once")
    return positions[0], positions[1]


def mirrored_differences(features, positive: np.ndarray, negative: np.ndarray):
    difference = features[positive] - features[negative]
    matrix = sparse.vstack([difference, -difference]).tocsr()
    targets = np.concatenate([np.ones(len(positive)), -np.ones(len(positive))])
    return matrix, targets


def linear_estimator(name: str, seed: int, params: dict):
    if name == "pairwise_logreg":
        return LogisticRegression(
            C=params["lr_C"], fit_intercept=False, max_iter=params["lr_max_iter"], random_state=seed
        )
    return LinearSVC(
        C=params["svm_C"], fit_intercept=False, dual=False, max_iter=params["svm_max_iter"], random_state=seed
    )


class ScoreCalibration:
    def __init__(self, scores: np.ndarray, labels: np.ndarray):
        self.center = float(scores.mean())
        self.scale = float(scores.std()) or 1.0
        standardized = (scores - self.center) / self.scale
        fitted = LogisticRegression().fit(standardized.reshape(-1, 1), labels)
        slope, intercept = float(fitted.coef_[0, 0]), float(fitted.intercept_[0])
        self.slope, self.intercept = (slope, intercept) if slope > 0 else (1.0, 0.0)
        self.offset = self.center - self.scale * self.intercept / self.slope

    def probability(self, scores: np.ndarray) -> np.ndarray:
        return expit(self.slope * (scores - self.offset) / self.scale)


class PairwiseModel:
    def __init__(self, name: str, features, train: pd.DataFrame, pairs: pd.DataFrame, seed: int, params: dict):
        matrix, targets = mirrored_differences(features, *pair_positions(train, pairs))
        self.estimator = linear_estimator(name, seed, params).fit(matrix, targets)
        self.calibration = ScoreCalibration(self.raw_score(features), train["label"].to_numpy())

    def raw_score(self, features) -> np.ndarray:
        return self.estimator.decision_function(features)

    def score(self, features) -> np.ndarray:
        return self.raw_score(features) - self.calibration.offset

    def probability(self, features) -> np.ndarray:
        return self.calibration.probability(self.raw_score(features))

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.svm import SVC

CLIP = 1e-6


def log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, CLIP, 1 - CLIP)
    return np.log(clipped) - np.log1p(-clipped)


class LogisticModel:
    def __init__(self, features, train: pd.DataFrame, seed: int, params: dict):
        self.estimator = LogisticRegression(C=params["lr_C"], max_iter=params["lr_max_iter"], random_state=seed)
        self.estimator.fit(features, train["label"])

    def score(self, features) -> np.ndarray:
        return self.estimator.decision_function(features)

    def probability(self, features) -> np.ndarray:
        return self.estimator.predict_proba(features)[:, 1]


def calibration_splits(features, train: pd.DataFrame, folds: int) -> list:
    labels = train["label"].to_numpy()
    if "group_id" in train.columns:
        groups = train["group_id"].to_numpy()
        folds = min(folds, len(np.unique(groups)))
        return list(GroupKFold(n_splits=folds).split(features, labels, groups))
    folds = min(folds, int(np.bincount(labels).min()))
    return list(StratifiedKFold(n_splits=folds).split(features, labels))


class SupportVectorModel:
    def __init__(self, features, train: pd.DataFrame, seed: int, params: dict):
        machine = SVC(C=params["svm_C"], kernel=params["svm_kernel"], gamma=params["svm_gamma"])
        splits = calibration_splits(features, train, params["calibration_folds"])
        self.calibrated = CalibratedClassifierCV(machine, method="sigmoid", cv=splits, ensemble=False)
        self.calibrated.fit(features, train["label"])
        self.machine = self.calibrated.calibrated_classifiers_[0].estimator

    def score(self, features) -> np.ndarray:
        return self.machine.decision_function(features)

    def probability(self, features) -> np.ndarray:
        return self.calibrated.predict_proba(features)[:, 1]


class ForestModel:
    def __init__(self, features, train: pd.DataFrame, seed: int, params: dict):
        self.estimator = RandomForestClassifier(
            n_estimators=params["rf_n_estimators"],
            criterion=params["rf_criterion"],
            max_depth=params["rf_max_depth"],
            random_state=seed,
            n_jobs=params["n_jobs"],
        )
        self.estimator.fit(features, train["label"])

    def score(self, features) -> np.ndarray:
        return log_odds(self.probability(features))

    def probability(self, features) -> np.ndarray:
        return self.estimator.predict_proba(features)[:, 1]


class SoftVotingModel:
    def __init__(self, features, train: pd.DataFrame, seed: int, params: dict):
        self.members = [
            member(features, train, seed, params) for member in (ForestModel, LogisticModel, SupportVectorModel)
        ]

    def score(self, features) -> np.ndarray:
        return log_odds(self.probability(features))

    def probability(self, features) -> np.ndarray:
        return np.mean([member.probability(features) for member in self.members], axis=0)

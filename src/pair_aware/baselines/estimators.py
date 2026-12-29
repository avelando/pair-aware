from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

CLIP = 1e-6

type MarginEstimator = LogisticRegression | LinearSVC | SVC


def log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, CLIP, 1 - CLIP)
    return np.log(clipped) - np.log1p(-clipped)


def margin_estimator(name: str, relational: bool, seed: int, params: dict) -> MarginEstimator:
    if name.endswith("_logreg"):
        return LogisticRegression(
            C=params["lr_C"],
            solver="lbfgs",
            l1_ratio=0.0,
            tol=1e-4,
            class_weight=None,
            fit_intercept=not relational,
            max_iter=params["lr_max_iter"],
            random_state=seed,
        )
    if name.endswith("_linear_svm"):
        return LinearSVC(
            C=params["svm_C"],
            loss="squared_hinge",
            penalty="l2",
            dual=False,
            tol=1e-4,
            class_weight=None,
            fit_intercept=not relational,
            max_iter=params["svm_max_iter"],
            random_state=seed,
        )
    return SVC(
        C=params["svm_C"],
        kernel="rbf",
        gamma=params["svm_gamma"],
        cache_size=512,
        max_iter=params["rbf_max_iter"],
    )


def converged(estimator: MarginEstimator) -> bool:
    return bool(
        getattr(estimator, "fit_status_", 0) == 0
        and (estimator.max_iter < 0 or np.max(estimator.n_iter_) < estimator.max_iter)
    )


class ScoreCalibration:
    def __init__(self, scores: np.ndarray, labels: np.ndarray):
        center = float(scores.mean())
        scale = float(scores.std()) or 1.0
        standardized = ((scores - center) / scale).reshape(-1, 1)
        fitted = LogisticRegression().fit(standardized, labels)
        coefficient = float(fitted.coef_[0, 0])
        self.fitted_slope = coefficient / scale
        self.fitted_intercept = float(fitted.intercept_[0]) - self.fitted_slope * center
        self.fallback = coefficient <= 0
        self.slope = 1.0 / scale if self.fallback else self.fitted_slope
        self.offset = center if self.fallback else center - scale * float(fitted.intercept_[0]) / coefficient
        self.intercept = -self.slope * self.offset
        self.converged = converged(fitted)

    def probability(self, scores: np.ndarray) -> np.ndarray:
        return expit(self.slope * (scores - self.offset))

    def record(self) -> dict:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "offset": self.offset,
            "fitted_slope": self.fitted_slope,
            "fitted_intercept": self.fitted_intercept,
            "fallback": "non_positive_slope" if self.fallback else None,
            "converged": self.converged,
        }


@dataclass
class MarginModel:
    estimator: MarginEstimator
    calibration: ScoreCalibration
    relational: bool

    def score(self, features: csr_matrix) -> np.ndarray:
        raw = self.estimator.decision_function(features)
        return raw - self.calibration.offset if self.relational else raw

    def probability(self, features: csr_matrix) -> np.ndarray:
        return self.calibration.probability(self.estimator.decision_function(features))


class ForestModel:
    def __init__(self, features: csr_matrix, labels: np.ndarray, seed: int, params: dict):
        self.estimator = RandomForestClassifier(
            n_estimators=params["rf_n_estimators"],
            criterion=params["rf_criterion"],
            max_depth=params["rf_max_depth"],
            random_state=seed,
            n_jobs=params["n_jobs"],
        ).fit(features, labels)

    def score(self, features: csr_matrix) -> np.ndarray:
        return log_odds(self.probability(features))

    def probability(self, features: csr_matrix) -> np.ndarray:
        return self.estimator.predict_proba(features)[:, 1]


@dataclass
class SoftVotingModel:
    members: list[MarginModel | ForestModel]

    def score(self, features: csr_matrix) -> np.ndarray:
        return log_odds(self.probability(features))

    def probability(self, features: csr_matrix) -> np.ndarray:
        return np.mean([member.probability(features) for member in self.members], axis=0)

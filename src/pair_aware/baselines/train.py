from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from pair_aware.baselines.estimators import (
    ForestModel,
    MarginModel,
    ScoreCalibration,
    SoftVotingModel,
    converged,
    margin_estimator,
)
from pair_aware.baselines.features import build_vectorizer
from pair_aware.baselines.pairwise import mirrored_differences, pair_positions
from pair_aware.baselines.parameters import MAX_THREADS, resolve_parameters
from pair_aware.schema import NEGATIVE, POSITIVE, require_split

CONVENTIONAL = ("tfidf_logreg", "tfidf_linear_svm", "tfidf_rbf_svm", "tfidf_random_forest", "tfidf_ensemble")
PAIRWISE = ("pairwise_logreg", "pairwise_linear_svm")
ENSEMBLE_MEMBERS = ("tfidf_logreg", "tfidf_rbf_svm")
SEED_DEPENDENT = ("tfidf_random_forest", "tfidf_ensemble")

PairBuilder = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass
class Baseline:
    name: str
    seed: int
    seed_dependent: bool
    params: dict
    vectorizer: TfidfVectorizer
    model: MarginModel | ForestModel | SoftVotingModel
    record: dict

    def score(self, texts: Iterable[str]) -> np.ndarray:
        with threadpool_limits(MAX_THREADS):
            return np.asarray(self.model.score(self.vectorizer.transform(texts)), dtype=float)

    def probability(self, texts: Iterable[str]) -> np.ndarray:
        with threadpool_limits(MAX_THREADS):
            return np.asarray(self.model.probability(self.vectorizer.transform(texts)), dtype=float)


def check_request(name: str, pairs: pd.DataFrame | None, rebuild_pairs: PairBuilder | None) -> None:
    if name not in CONVENTIONAL and name not in PAIRWISE:
        raise ValueError(f"Unknown baseline: {name}")
    if name in CONVENTIONAL and (pairs is not None or rebuild_pairs is not None):
        raise ValueError(f"{name} learns from single texts and does not accept pairs")
    if name in PAIRWISE and (pairs is None or rebuild_pairs is None):
        raise ValueError(f"{name} requires a pairs table and rebuild_pairs")


def grouped_splits(train: pd.DataFrame, folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if "group_id" not in train or train["group_id"].isna().any():
        raise ValueError("Calibration requires a group_id for every training example")
    groups = train["group_id"].to_numpy()
    count = min(folds, train["group_id"].nunique())
    if count < 2:
        raise ValueError("Calibration requires at least two folds and two training groups")
    labels = train["label"].to_numpy()
    splits = list(GroupKFold(n_splits=count).split(train, labels, groups))
    if any(len(np.unique(labels[fit])) != 2 for fit, _ in splits):
        raise ValueError("Each calibration training fold must contain both classes")
    return splits


def estimator_data(
    features: csr_matrix, train: pd.DataFrame, pairs: pd.DataFrame | None, relational: bool
) -> tuple[csr_matrix, np.ndarray]:
    if relational:
        return mirrored_differences(features, *pair_positions(train, pairs))
    return features, train["label"].to_numpy()


def calibrate(
    names: tuple[str, ...],
    train: pd.DataFrame,
    seed: int,
    params: dict,
    rebuild_pairs: PairBuilder | None,
) -> tuple[dict[str, ScoreCalibration], dict[str, list[bool]]]:
    relational = rebuild_pairs is not None
    scores = {name: np.empty(len(train)) for name in names}
    fold_convergence: dict[str, list[bool]] = {name: [] for name in names}
    for fit, held_out in grouped_splits(train, params["calibration_folds"]):
        subset = train.iloc[fit]
        vectorizer = build_vectorizer(subset, params)
        features = vectorizer.fit_transform(subset["text"])
        held_features = vectorizer.transform(train.iloc[held_out]["text"])
        pairs = rebuild_pairs(subset.copy()) if rebuild_pairs is not None else None
        matrix, labels = estimator_data(features, subset, pairs, relational)
        for name in names:
            estimator = margin_estimator(name, relational, seed, params).fit(matrix, labels)
            scores[name][held_out] = estimator.decision_function(held_features)
            fold_convergence[name].append(converged(estimator))
    labels = train["label"].to_numpy()
    return {name: ScoreCalibration(values, labels) for name, values in scores.items()}, fold_convergence


def fit_margin_models(
    names: tuple[str, ...],
    train: pd.DataFrame,
    pairs: pd.DataFrame | None,
    seed: int,
    params: dict,
    rebuild_pairs: PairBuilder | None,
) -> tuple[TfidfVectorizer, csr_matrix, dict[str, MarginModel], dict[str, dict]]:
    relational = rebuild_pairs is not None
    if relational:
        pair_positions(train, pairs)
    calibrations, fold_convergence = calibrate(names, train, seed, params, rebuild_pairs)
    vectorizer = build_vectorizer(train, params)
    features = vectorizer.fit_transform(train["text"])
    matrix, labels = estimator_data(features, train, pairs, relational)
    models, records = {}, {}
    for name in names:
        estimator = margin_estimator(name, relational, seed, params).fit(matrix, labels)
        calibration = calibrations[name]
        folds = fold_convergence[name]
        final_converged = converged(estimator)
        models[name] = MarginModel(estimator, calibration, relational)
        records[name] = {
            "converged": final_converged and all(folds) and calibration.converged,
            "final_converged": final_converged,
            "fold_converged": folds,
            "calibration": {"folds": len(folds), **calibration.record()},
        }
    return vectorizer, features, models, records


def train_baseline(
    name: str,
    train: pd.DataFrame,
    pairs: pd.DataFrame | None,
    seed: int,
    params: dict | None = None,
    rebuild_pairs: PairBuilder | None = None,
) -> Baseline:
    check_request(name, pairs, rebuild_pairs)
    require_split(train, "train")
    if set(train["label"]) != {NEGATIVE, POSITIVE}:
        raise ValueError("Baseline training requires both binary classes")
    resolved = resolve_parameters(params)
    train = train.sort_values("example_id", kind="stable").reset_index(drop=True)
    model: MarginModel | ForestModel | SoftVotingModel
    record: dict
    with threadpool_limits(resolved["n_jobs"]):
        if name == "tfidf_random_forest":
            vectorizer = build_vectorizer(train, resolved)
            features = vectorizer.fit_transform(train["text"])
            model = ForestModel(features, train["label"].to_numpy(), seed, resolved)
            record = {"converged": True}
        else:
            names = ENSEMBLE_MEMBERS if name == "tfidf_ensemble" else (name,)
            vectorizer, features, members, records = fit_margin_models(
                names, train, pairs, seed, resolved, rebuild_pairs
            )
            if name == "tfidf_ensemble":
                forest = ForestModel(features, train["label"].to_numpy(), seed, resolved)
                model = SoftVotingModel([*members.values(), forest])
                record = {"converged": all(item["converged"] for item in records.values()), "members": records}
            else:
                model, record = members[name], records[name]
    return Baseline(name, seed, name in SEED_DEPENDENT, resolved, vectorizer, model, record)

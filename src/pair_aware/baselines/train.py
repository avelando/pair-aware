from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from pair_aware.baselines.estimators import ForestModel, LogisticModel, SoftVotingModel, SupportVectorModel
from pair_aware.baselines.features import build_vectorizer
from pair_aware.baselines.pairwise import PairwiseModel
from pair_aware.baselines.parameters import MAX_THREADS, resolve_parameters
from pair_aware.schema import require_split

CONVENTIONAL = {
    "tfidf_logreg": LogisticModel,
    "tfidf_svm": SupportVectorModel,
    "tfidf_random_forest": ForestModel,
    "tfidf_ensemble": SoftVotingModel,
}
PAIRWISE = ("pairwise_logreg", "pairwise_svm")
SEED_DEPENDENT = ("tfidf_random_forest", "tfidf_ensemble")


@dataclass
class Baseline:
    name: str
    seed: int
    seed_dependent: bool
    params: dict
    vectorizer: TfidfVectorizer
    model: object

    def score(self, texts: Iterable[str]) -> np.ndarray:
        with threadpool_limits(MAX_THREADS):
            return np.asarray(self.model.score(self.vectorizer.transform(texts)), dtype=float)

    def probability(self, texts: Iterable[str]) -> np.ndarray:
        with threadpool_limits(MAX_THREADS):
            return np.asarray(self.model.probability(self.vectorizer.transform(texts)), dtype=float)


def check_request(name: str, pairs: pd.DataFrame | None) -> None:
    if name not in CONVENTIONAL and name not in PAIRWISE:
        raise ValueError(f"Unknown baseline: {name}")
    if name in CONVENTIONAL and pairs is not None:
        raise ValueError(f"{name} learns from single texts and does not accept pairs")
    if name in PAIRWISE and pairs is None:
        raise ValueError(f"{name} requires a pairs table")


def fit_model(name: str, features, train: pd.DataFrame, pairs: pd.DataFrame | None, seed: int, params: dict):
    if name in PAIRWISE:
        return PairwiseModel(name, features, train, pairs, seed, params)
    return CONVENTIONAL[name](features, train, seed, params)


def train_baseline(
    name: str,
    train: pd.DataFrame,
    validation: pd.DataFrame | None,
    pairs: pd.DataFrame | None,
    seed: int,
    params: dict | None = None,
) -> Baseline:
    check_request(name, pairs)
    resolved = resolve_parameters(params)
    require_split(train, "train")
    if validation is not None:
        require_split(validation, "validation")
    train = train.sort_values("example_id", kind="stable").reset_index(drop=True)
    with threadpool_limits(MAX_THREADS):
        vectorizer = build_vectorizer(train, resolved)
        model = fit_model(name, vectorizer.transform(train["text"]), train, pairs, seed, resolved)
    return Baseline(name, seed, name in SEED_DEPENDENT, resolved, vectorizer, model)

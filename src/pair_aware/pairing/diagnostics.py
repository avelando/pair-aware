import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from pair_aware.pairing.tables import split_by_label

WORD = re.compile(r"\w+")
NGRAM_SIZE = 3
SIMILARITY_BLOCK = 256
NEAREST_TOLERANCE = 1e-6


class _PairScores(NamedTuple):
    rows: np.ndarray
    columns: np.ndarray
    cosine: np.ndarray


def describe_pairs(train: pd.DataFrame, pairs: pd.DataFrame, embeddings: np.ndarray) -> dict:
    positives, negatives = split_by_label(train)
    order = pd.Index(train["example_id"]).get_indexer(pd.concat([positives["example_id"], negatives["example_id"]]))
    vectors = normalize_embeddings(embeddings, len(train))
    return describe_tables(positives, negatives, [pairs], vectors[order])[0]


def normalize_embeddings(embeddings: np.ndarray, size: int) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != size or not vectors.shape[1]:
        raise ValueError("Expected one embedding vector per training text")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain non-finite values")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)


def describe_tables(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    tables: list[pd.DataFrame],
    normalized: np.ndarray,
    nearest: np.ndarray | None = None,
) -> list[dict]:
    positive_vectors, negative_vectors = np.split(normalized, [len(positives)])
    scores = []
    for pairs in tables:
        rows = _positions(positives, pairs["positive_id"])
        columns = _positions(negatives, pairs["negative_id"])
        cosine = np.einsum("ij,ij->i", positive_vectors[rows], negative_vectors[columns])
        scores.append(_PairScores(rows, columns, cosine))
    if nearest is None:
        nearest = _nearest_scores(positive_vectors, negative_vectors, scores)
    return [_describe(positives, negatives, selected, nearest) for selected in scores]


def _nearest_scores(positives: np.ndarray, negatives: np.ndarray, scores: list[_PairScores]) -> np.ndarray:
    selected = np.full(len(positives), -np.inf, dtype=positives.dtype)
    for rows, _, cosine in scores:
        np.maximum.at(selected, rows, cosine)
    remaining = np.flatnonzero(np.isfinite(selected))
    nearest = np.full_like(selected, -np.inf)
    for start in range(0, len(negatives), SIMILARITY_BLOCK):
        vectors = positives if len(remaining) == len(positives) else positives[remaining]
        block = (vectors @ negatives[start : start + SIMILARITY_BLOCK].T).max(axis=1)
        nearest[remaining] = np.maximum(nearest[remaining], block)
        remaining = remaining[nearest[remaining] - selected[remaining] <= NEAREST_TOLERANCE]
        if not len(remaining):
            break
    return nearest


def _describe(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    scores: _PairScores,
    nearest: np.ndarray,
) -> dict:
    rows, columns, chosen = scores
    left, right = positives.iloc[rows], negatives.iloc[columns]
    return {
        "cosine_similarity": _summary(np.clip(chosen, -1, 1)),
        **_lexical(left["text"], right["text"]),
        "nearest_negative_share": float(np.isclose(chosen, nearest[rows], atol=NEAREST_TOLERANCE, rtol=0).mean()),
        "real_pair_overlap": float(np.mean(left["pair_id"].to_numpy() == right["pair_id"].to_numpy())),
    }


def _positions(frame: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    positions = pd.Index(frame["example_id"]).get_indexer(ids)
    if not len(positions) or (positions < 0).any() or ids.duplicated().any():
        raise ValueError("Expected a nonempty pair table with distinct known ids in each column")
    return positions


def _summary(values: np.ndarray) -> dict[str, float]:
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return {
        "mean": float(values.mean(dtype=np.float64)),
        "sd": float(values.std(dtype=np.float64)),
        "min": float(values.min()),
        "p25": float(q1),
        "median": float(median),
        "p75": float(q3),
        "max": float(values.max()),
    }


def _lexical(left: pd.Series, right: pd.Series) -> dict[str, float]:
    differences = left.str.len().to_numpy() - right.str.len().to_numpy()
    maximum = np.maximum(left.str.len().to_numpy(), right.str.len().to_numpy())
    return {
        "word_jaccard": float(
            np.mean(
                [
                    _jaccard(set(WORD.findall(a.casefold())), set(WORD.findall(b.casefold())))
                    for a, b in zip(left, right, strict=True)
                ]
            )
        ),
        "char_ngram_similarity": float(
            np.mean([_jaccard(_ngrams(a.casefold()), _ngrams(b.casefold())) for a, b in zip(left, right, strict=True)])
        ),
        "absolute_length_difference": float(np.abs(differences).mean()),
        "relative_length_difference": float((np.abs(differences) / np.maximum(maximum, 1)).mean()),
    }


def _ngrams(text: str) -> set[str]:
    if len(text) < NGRAM_SIZE:
        return {text} if text else set()
    return {text[i : i + NGRAM_SIZE] for i in range(len(text) - NGRAM_SIZE + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0

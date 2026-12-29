from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from pair_aware.data.grouping import CHUNK_SIZE, NEAR_THRESHOLD, near_vectorizer

PASSAGE_THRESHOLD = 0.5
SHINGLE_SIZE = 5
LONG_PASSAGE_SHINGLES = 10
RULES = ("loose_key", "near_duplicate", "shared_passage")


@dataclass(frozen=True)
class Overlap:
    links: dict[str, set[tuple[int, int]]]
    max_similarity: float
    max_containment: float

    def indices(self) -> dict[str, set[int]]:
        return {rule: {left for left, _ in links} for rule, links in self.links.items()}


def shingles(key: str) -> Iterable[str]:
    words = key.split()
    return (" ".join(words[start : start + SHINGLE_SIZE]) for start in range(len(words) - SHINGLE_SIZE + 1))


def score_links(
    left: list[str], right: list[str], passage: bool, minimum_shared: int = 1
) -> tuple[set[tuple[int, int]], float]:
    if not left or not right:
        return set(), 0.0
    vectorizer = CountVectorizer(analyzer=shingles, binary=True, dtype=np.int32) if passage else near_vectorizer()
    try:
        matrix = vectorizer.fit_transform(left + right)
    except ValueError as error:
        if "empty vocabulary" not in str(error):
            raise
        return set(), 0.0
    reference = matrix[len(left) :].T.tocsr()
    sizes = np.diff(matrix.indptr)
    threshold = PASSAGE_THRESHOLD if passage else NEAR_THRESHOLD - 1e-6
    found: set[tuple[int, int]] = set()
    maximum = 0.0
    for start in range(0, len(left), CHUNK_SIZE):
        block = (matrix[start : min(start + CHUNK_SIZE, len(left))] @ reference).tocoo()
        rows = block.row + start
        scores = block.data
        if passage:
            scores = scores / np.minimum(sizes[rows], sizes[block.col + len(left)])
        maximum = max(maximum, float(scores.max(initial=0)))
        selected = (scores >= threshold) & (block.data >= minimum_shared if passage else True)
        found.update(zip(rows[selected].tolist(), block.col[selected].tolist()))
    return found, min(maximum, 1.0)


def compare(left: list[str], right: list[str]) -> Overlap:
    indices: dict[str, list[int]] = {}
    for index, text in enumerate(right):
        indices.setdefault(text, []).append(index)
    exact = {(i, j) for i, text in enumerate(left) for j in indices.get(text, [])}
    near, similarity = score_links(left, right, passage=False)
    passage, containment = score_links(left, right, passage=True)
    return Overlap(dict(zip(RULES, (exact, near, passage))), similarity, containment)

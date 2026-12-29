import hashlib
from collections.abc import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NEAR_THRESHOLD = 0.9
NGRAM_RANGE = (4, 5)
MAX_FEATURES = 300_000
CHUNK_SIZE = 500


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        self.parent[self.find(right)] = self.find(left)

    def groups(self) -> list[list[int]]:
        members: dict[int, list[int]] = {}
        for item in range(len(self.parent)):
            members.setdefault(self.find(item), []).append(item)
        return list(members.values())


def shared_text_links(pair_keys: list[tuple[str, str]]) -> Iterable[tuple[int, int]]:
    owner: dict[str, int] = {}
    for index, members in enumerate(pair_keys):
        for key in dict.fromkeys(members):
            first = owner.setdefault(key, index)
            if first != index:
                yield first, index


def near_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=NGRAM_RANGE,
        max_features=MAX_FEATURES,
        dtype=np.float32,
    )


def near_duplicates(texts: list[str], threshold: float = NEAR_THRESHOLD) -> list[tuple[int, int]]:
    if len(texts) < 2:
        return []
    vectorizer = near_vectorizer()
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []
    transposed = matrix.T.tocsr()
    found = []
    for start in range(0, matrix.shape[0], CHUNK_SIZE):
        similarity = (matrix[start : start + CHUNK_SIZE] @ transposed).tocoo()
        selected = similarity.data >= threshold - 1e-6
        rows = similarity.row[selected] + start
        columns = similarity.col[selected]
        found += [(int(i), int(j)) for i, j in zip(rows, columns) if i < j]
    return sorted(found)


def group_digest(pair_keys: list[tuple[str, str]], group: list[int]) -> str:
    content = "\n".join(sorted(key for index in group for key in pair_keys[index]))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_groups(pair_keys: list[tuple[str, str]], extra_links: Iterable[tuple[int, int]] = ()) -> list[list[int]]:
    union = UnionFind(len(pair_keys))
    for left, right in shared_text_links(pair_keys):
        union.union(left, right)
    for left, right in extra_links:
        union.union(left, right)
    return union.groups()

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pair_aware.data.text import WORD
from pair_aware.schema import NEGATIVE, POSITIVE

MEASURES = ("cosine", "word_jaccard", "word_edits", "edited_share", "length_difference")
BANDED = ("cosine", "word_jaccard", "edited_share", "length_difference")
BANDS = ("lowest", "low", "high", "highest")
RECURRING_PAIRS = 10
RECURRING_SHARE = 0.9


@dataclass(frozen=True)
class Marked:
    positive: frozenset[str]
    negative: frozenset[str]


def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def edit_distance(left: list[str], right: list[str]) -> int:
    codes: dict[str, int] = {}
    first, second = (
        np.array([codes.setdefault(word, len(codes)) for word in side], dtype=int) for side in (left, right)
    )
    steps = np.arange(len(second) + 1)
    row = steps
    for index, code in enumerate(first, start=1):
        replaced = row[:-1] + (second != code)
        best = np.r_[index, np.minimum(replaced, row[1:] + 1)]
        row = np.minimum.accumulate(best - steps) + steps
    return int(row[-1])


def compare_words(left: str, right: str) -> dict[str, float]:
    first, second = words(left), words(right)
    union, longest = set(first) | set(second), max(len(first), len(second), 1)
    edits = edit_distance(first, second)
    return {
        "word_jaccard": len(set(first) & set(second)) / len(union) if union else 1.0,
        "word_edits": edits,
        "edited_share": edits / longest,
        "length_difference": abs(len(first) - len(second)) / longest,
    }


def original_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    positives, negatives = (
        frame.loc[frame["label"] == label, ["pair_id", "example_id"]] for label in (POSITIVE, NEGATIVE)
    )
    linked = positives.merge(negatives, on="pair_id", validate="one_to_one")
    if not len(frame) == 2 * len(linked) > 0:
        raise ValueError("Expected complete pairs")
    return linked.rename(columns={"example_id_x": "positive_id", "example_id_y": "negative_id"})


def pair_values(frame: pd.DataFrame, pairs: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    index = pd.Index(frame["example_id"])
    left, right = (index.get_indexer(pairs[name]) for name in ("positive_id", "negative_id"))
    if min(left.min(), right.min()) < 0:
        raise ValueError("Pairs refer to unknown examples")
    texts = frame["text"].to_numpy()
    lexical = pd.DataFrame([compare_words(texts[a], texts[b]) for a, b in zip(left, right)])
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = np.einsum("ij,ij->i", unit[left], unit[right])
    return pairs.reset_index(drop=True).assign(cosine=cosine, **lexical)


def summarize(values: pd.DataFrame) -> list[dict]:
    rows = []
    for measure in MEASURES:
        column = values[measure]
        quartiles = column.quantile([0.25, 0.5, 0.75]).tolist()
        rows.append(
            {
                "measure": measure,
                "pairs": len(column),
                "mean": column.mean(),
                "sd": column.std(ddof=0),
                **dict(zip(("p25", "median", "p75"), quartiles)),
            }
        )
    return rows


def band_limits(training: pd.DataFrame) -> dict[str, list[float]]:
    return {measure: training[measure].quantile([0.25, 0.5, 0.75]).tolist() for measure in BANDED}


def assign_bands(values: pd.DataFrame, limits: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {name: np.array(BANDS)[np.searchsorted(limits[name], values[name], side="left")] for name in BANDED},
        index=values.index,
    )


def one_sided_words(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pair, members in frame.groupby("pair_id"):
        sides = members.set_index("label")["text"].map(lambda text: frozenset(words(text)))
        positive, negative = sides[POSITIVE], sides[NEGATIVE]
        rows.append({"pair_id": pair, "positive": positive - negative, "negative": negative - positive})
    return pd.DataFrame(rows)


def recurring_edits(training: pd.DataFrame) -> Marked:
    edits = one_sided_words(training)
    counts = {side: Counter(word for found in edits[side] for word in found) for side in ("positive", "negative")}

    def typical(side: str, other: str) -> frozenset[str]:
        return frozenset(
            word
            for word, count in counts[side].items()
            if count >= RECURRING_PAIRS and count / (count + counts[other][word]) >= RECURRING_SHARE
        )

    return Marked(typical("positive", "negative"), typical("negative", "positive"))


def edit_kinds(frame: pd.DataFrame, marked: Marked) -> pd.Series:
    edits = one_sided_words(frame).set_index("pair_id")

    def kind(row: pd.Series) -> str:
        usual = bool(row["positive"] & marked.positive or row["negative"] & marked.negative)
        opposite = bool(row["positive"] & marked.negative or row["negative"] & marked.positive)
        return {(True, True): "both", (True, False): "usual side", (False, True): "opposite side"}.get(
            (usual, opposite), "none"
        )

    return edits.apply(kind, axis=1).rename("recurring_edits")

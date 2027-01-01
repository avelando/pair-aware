import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pair_aware.paths import DEVELOPMENT_DIR

NEGATIVE = 0
POSITIVE = 1
SPLITS = ("train", "validation", "test")
UNPAIRED = "none"
PAIR_TYPES = ("counterfactual", "minimal", "parallel", "topic", UNPAIRED)
EXAMPLE_COLUMNS = (
    "example_id",
    "corpus",
    "language",
    "variety",
    "pair_id",
    "group_id",
    "pair_type",
    "text",
    "label",
    "label_name",
    "split",
)
SCORE_COLUMNS = ("example_id", "pair_id", "label", "score", "probability")


@dataclass(frozen=True)
class Example:
    example_id: str
    corpus: str
    language: str
    variety: str
    pair_id: str
    group_id: str
    pair_type: str
    text: str
    label: int
    label_name: str
    split: str


def require_split(frame: pd.DataFrame, split: str) -> None:
    if "split" in frame.columns and not (frame["split"] == split).all():
        raise ValueError(f"Expected only {split} examples")


def rows_signature(frame: pd.DataFrame) -> str:
    rows = frame.sort_values("example_id")[["example_id", "pair_id", "label"]]
    content = [
        [str(example), str(pair), int(label)] for example, pair, label in rows.itertuples(index=False, name=None)
    ]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_development(corpus: str, root: Path = DEVELOPMENT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    from pair_aware.data.storage import read_examples

    train = read_examples(root / corpus / "train.jsonl")
    validation = read_examples(root / corpus / "validation.jsonl")
    require_split(train, "train")
    require_split(validation, "validation")
    return train, validation

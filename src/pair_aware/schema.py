import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from pair_aware.paths import PROCESSED_DIR

NEGATIVE = 0
POSITIVE = 1
SPLITS = ("train", "validation", "test")
PAIR_TYPES = ("counterfactual", "parallel", "topic")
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


def write_examples(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_examples(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as handle:
        frame = pd.DataFrame([json.loads(line) for line in handle])
    missing = set(EXAMPLE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return frame[list(EXAMPLE_COLUMNS)]


def require_split(frame: pd.DataFrame, split: str) -> None:
    if "split" in frame.columns and not (frame["split"] == split).all():
        raise ValueError(f"Expected only {split} examples")


def load_corpus(corpus: str, split: str | None = None) -> pd.DataFrame:
    frame = read_examples(PROCESSED_DIR / corpus / "examples.jsonl")
    if split is None:
        return frame
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return frame[frame["split"] == split].reset_index(drop=True)

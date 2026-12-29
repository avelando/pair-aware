import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from pair_aware.paths import DEVELOPMENT_DIR, EVALUATION_DIR
from pair_aware.schema import EXAMPLE_COLUMNS, Example


def partition_path(corpus: str, split: str) -> Path:
    root = {"train": DEVELOPMENT_DIR, "validation": DEVELOPMENT_DIR, "test": EVALUATION_DIR}[split]
    return root / corpus / f"{split}.jsonl"


def write_atomically(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def write_report(path: Path, report: dict) -> None:
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_atomically(path, content.encode("utf-8"))


def write_examples(examples: list[Example], path: Path) -> None:
    content = "".join(json.dumps(asdict(example), ensure_ascii=False) + "\n" for example in examples)
    write_atomically(path, content.encode("utf-8"))


def read_examples(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if any(set(row) != set(EXAMPLE_COLUMNS) for row in rows):
        raise ValueError(f"Invalid example columns in {path}")
    return pd.DataFrame(rows, columns=EXAMPLE_COLUMNS)

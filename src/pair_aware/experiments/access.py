import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pair_aware.experiments import preflight
from pair_aware.experiments.errors import CampaignError, PreflightError
from pair_aware.experiments.project import Project
from pair_aware.schema import EXAMPLE_COLUMNS

DEVELOPMENT_SPLITS = ("train", "validation")
TEST_SPLITS = ("test",)

_GRANT = object()


@dataclass(frozen=True)
class Authorization:
    commit: str
    corpora_sha256: dict[str, str]
    grant: object = None

    def __post_init__(self) -> None:
        if self.grant is not _GRANT:
            raise PreflightError("Authorization can only come from the official preflight")


def _corpus_path(project: Project, corpus: str) -> Path:
    path = project.processed_dir / corpus / "examples.jsonl"
    if not path.is_file():
        raise CampaignError(f"Processed corpus is missing: {corpus}")
    return path


def corpus_sha256(project: Project, corpus: str) -> str:
    with _corpus_path(project, corpus).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def authorize(project: Project, config_path: Path, planned: int, corpora: list[str]) -> Authorization:
    hashes = {corpus: corpus_sha256(project, corpus) for corpus in corpora}
    commit = preflight.verify(project, config_path, planned, hashes)
    return Authorization(commit, hashes, _GRANT)


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(EXAMPLE_COLUMNS))


def _rows(lines: Iterable[bytes], splits: tuple[str, ...], digest) -> list[dict]:
    kept = []
    for line in lines:
        digest.update(line)
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] in splits:
            kept.append(row)
    return kept


def _read(project: Project, corpus: str, splits: tuple[str, ...]) -> tuple[list[dict], str]:
    digest = hashlib.sha256()
    with _corpus_path(project, corpus).open("rb") as handle:
        rows = _rows(handle, splits, digest)
    return rows, digest.hexdigest()


def _split_frame(rows: list[dict], corpus: str, split: str) -> pd.DataFrame:
    chosen = [row for row in rows if row["split"] == split]
    if not chosen:
        raise CampaignError(f"{corpus} has no {split} rows")
    return _to_frame(chosen)


def load_development(project: Project, corpus: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, _ = _read(project, corpus, DEVELOPMENT_SPLITS)
    return tuple(_split_frame(rows, corpus, split) for split in DEVELOPMENT_SPLITS)


def load_test(project: Project, corpus: str, authorization: Authorization) -> pd.DataFrame:
    if not isinstance(authorization, Authorization):
        raise PreflightError("Test data needs an official authorization")
    rows, digest = _read(project, corpus, TEST_SPLITS)
    if authorization.corpora_sha256.get(corpus) != digest:
        raise PreflightError(f"{corpus} is not the authorized corpus file")
    return _split_frame(rows, corpus, "test")

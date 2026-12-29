from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from pair_aware.baselines import PAIRWISE
from pair_aware.baselines.train import grouped_splits
from pair_aware.data.text import model_input
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.hashing import file_sha256
from pair_aware.experiments.matrix import RunSpec
from pair_aware.pairing import PAIR_STRATEGIES, PairArtifact, PairsNotPreparedError, resolve_pairs, select_fraction

PREPARATION = "Run python -m pair_aware.experiments.prepare_pairs --config FILE"


def model_frame(frame: pd.DataFrame, lowercase: bool) -> pd.DataFrame:
    return frame.assign(text=frame["text"].map(lambda text: model_input(text, lowercase)))


def training_subset(train: pd.DataFrame, spec: RunSpec) -> pd.DataFrame:
    return select_fraction(model_frame(train, spec.lowercase), spec.fraction, spec.seed)


def calibration_subsets(train: pd.DataFrame, spec: RunSpec) -> Iterator[pd.DataFrame]:
    if spec.baseline in PAIRWISE:
        ordered = train.sort_values("example_id", kind="stable").reset_index(drop=True)
        for fit, _ in grouped_splits(ordered, spec.settings["calibration_folds"]):
            yield ordered.iloc[fit]


def artifact_for(
    train: pd.DataFrame,
    spec: RunSpec,
    store: Path,
    *,
    require_prepared: bool = True,
) -> PairArtifact:
    try:
        return resolve_pairs(
            train, spec.strategy, spec.seed, spec.settings.get("epochs", 1), store, require_prepared=require_prepared
        )
    except (PairsNotPreparedError, ValueError, OSError) as error:
        raise CampaignError(f"Cannot resolve {spec.corpus}/{spec.strategy} pairs. {PREPARATION}. {error}") from error


def recorded_artifact(artifact: PairArtifact, store: Path) -> dict[str, str]:
    return {
        "key": artifact.key,
        "sha256": artifact.sha256,
        "record_sha256": file_sha256(store / artifact.key / "record.json"),
    }


def pair_artifacts(
    train: pd.DataFrame,
    spec: RunSpec,
    store: Path,
    *,
    require_prepared: bool = True,
) -> list[PairArtifact]:
    if spec.strategy not in PAIR_STRATEGIES:
        return []
    return [
        artifact_for(subset, spec, store, require_prepared=require_prepared)
        for subset in (train, *calibration_subsets(train, spec))
    ]


def check_prepared(store: Path, records: list[dict]) -> None:
    for record in records:
        directory = store / record["key"]
        for name, expected in (("pairs.csv", record["sha256"]), ("record.json", record["record_sha256"])):
            path = directory / name
            if not path.is_file() or file_sha256(path) != expected:
                raise CampaignError(f"Frozen pair artifact mismatch: {path}. {PREPARATION}.")

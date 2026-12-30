import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import torch

from pair_aware.baselines import train_baseline
from pair_aware.evaluation import fit_threshold
from pair_aware.experiments import access
from pair_aware.experiments.errors import PreflightError
from pair_aware.experiments.hashing import bytes_sha256, library_versions
from pair_aware.experiments.inputs import artifact_for, model_frame, recorded_artifact, training_subset
from pair_aware.experiments.matrix import RunSpec
from pair_aware.experiments.preflight import corpus_manifest
from pair_aware.experiments.project import Project
from pair_aware.pairing import PAIR_STRATEGIES, PairArtifact
from pair_aware.results.integrity import THRESHOLD_PROCEDURE, metrics_for
from pair_aware.results.registry import register, register_ids
from pair_aware.results.writer import prediction_bytes
from pair_aware.schema import load_development, rows_signature
from pair_aware.training import TrainingConfig, train_classifier
from pair_aware.training.resources import peak_ram_bytes, peak_vram_bytes, reset_peaks

type Predict = Callable[[pd.DataFrame], pd.DataFrame]
type Progress = Callable[[dict], None]
type PairTables = pd.DataFrame | list[pd.DataFrame] | None


@dataclass
class Context:
    project: Project
    root: Path
    device: str
    mode: str = "exploratory"
    authorization: access.Authorization | None = None


@dataclass
class Trained:
    predict: Predict
    history: list[dict] | None
    record: dict
    runtime: dict


@dataclass
class Outcome:
    identity: dict
    config: dict
    metrics: dict
    predictions: pd.DataFrame
    history: list[dict] | None
    runtime: dict


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def prediction_table(frame: pd.DataFrame, scores, probabilities) -> pd.DataFrame:
    return (
        frame[["example_id", "pair_id", "label"]].reset_index(drop=True).assign(score=scores, probability=probabilities)
    )


def train_baseline_run(
    spec: RunSpec,
    train: pd.DataFrame,
    pairs: pd.DataFrame | None,
    rebuild: Callable[[pd.DataFrame], pd.DataFrame] | None,
) -> Trained:
    if spec.baseline is None:
        raise ValueError("Baseline name is missing")
    reset_peaks(torch.device("cpu"))
    started = time.perf_counter()
    model = train_baseline(spec.baseline, train, pairs, spec.seed, spec.settings, rebuild)
    train_seconds = time.perf_counter() - started

    def predict(frame: pd.DataFrame) -> pd.DataFrame:
        texts = frame["text"].tolist()
        return prediction_table(frame, model.score(texts), model.probability(texts))

    runtime = {
        "train_seconds": train_seconds,
        "train_seconds_at_best": train_seconds,
        "validation_seconds": 0.0,
        "validation_seconds_at_best": None,
        "optimizer_steps": None,
        "optimizer_steps_at_best": None,
        "examples_processed": len(train),
        "examples_at_best": len(train),
        "tokens_processed": None,
        "tokens_at_best": None,
        "padded_tokens_processed": None,
        "padded_tokens_at_best": None,
        "best_epoch": None,
        "peak_vram_bytes": 0,
        "device": "cpu",
        "reused_fit": False,
    }
    return Trained(predict, None, {"baseline_record": model.record}, runtime)


def train_transformer_run(
    spec: RunSpec,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: PairTables,
    progress: Progress,
    device: str,
) -> Trained:
    result = train_classifier(TrainingConfig(**spec.settings), train, validation, pairs, on_progress=progress)

    def predict(frame: pd.DataFrame) -> pd.DataFrame:
        predictions = result.predict(frame["text"].tolist())
        return prediction_table(frame, predictions.scores, predictions.probabilities)

    selected = result.history[: result.best_epoch]
    runtime = {
        "train_seconds": result.train_seconds,
        "train_seconds_at_best": sum(row["train_seconds"] for row in selected),
        "validation_seconds": result.validation_seconds,
        "validation_seconds_at_best": sum(row["validation_seconds"] for row in selected),
        "optimizer_steps": result.optimizer_steps,
        "optimizer_steps_at_best": result.optimizer_steps_at_best,
        "examples_processed": result.examples_processed,
        "examples_at_best": result.examples_at_best,
        "tokens_processed": result.tokens_processed,
        "tokens_at_best": sum(row["tokens"] for row in selected),
        "padded_tokens_processed": result.padded_tokens_processed,
        "padded_tokens_at_best": sum(row["padded_tokens"] for row in selected),
        "best_epoch": result.best_epoch,
        "peak_vram_bytes": result.peak_vram_bytes,
        "device": torch.cuda.get_device_name() if device == "gpu" else "cpu",
        "reused_fit": False,
    }
    return Trained(predict, result.history, {"best_epoch": result.best_epoch}, runtime)


def timed_prediction(predict: Predict, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    started = time.perf_counter()
    predictions = predict(frame)
    return predictions, time.perf_counter() - started


def evaluation_subsets(
    project: Project,
    corpus: str,
    predictions: pd.DataFrame,
    expected_manifest: str,
) -> dict:
    if corpus != "imdb_contrast":
        return {}
    manifest, _ = corpus_manifest(project, corpus, expected_manifest)
    subsets = {"edited": manifest["edited_example_ids"]}
    overlap = manifest["reference_test_overlap_example_ids"]
    if overlap:
        outside = predictions[~predictions["example_id"].isin(overlap)]
        if outside["label"].nunique() == 2:
            subsets["outside_reference_test_overlap"] = sorted(outside["example_id"])
    return subsets


def registered_pairs(context: Context, artifact: PairArtifact) -> dict:
    path = context.project.pair_store / artifact.key / "pairs.csv"
    content = path.read_bytes()
    if bytes_sha256(content) != artifact.sha256:
        raise PreflightError(f"Pair table changed after resolution: {artifact.key}")
    return register(context.root, "pairs", content)


def execute(
    context: Context,
    spec: RunSpec,
    targets: list[dict],
    fit: dict,
    progress: Progress,
    commit: str | None,
) -> tuple[list[Outcome], bytes | None]:
    started_utc, started = utc_now(), time.perf_counter()
    all_train, validation = load_development(spec.corpus, context.project.development_dir)
    train = training_subset(all_train, spec)
    validation = model_frame(validation, spec.lowercase)
    train_ref = register_ids(context.root, train)
    validation_ref = register_ids(context.root, validation)
    if context.authorization is not None and fit["ids_sha256"] != {
        "train": train_ref["sha256"],
        "validation": validation_ref["sha256"],
    }:
        raise PreflightError(f"Training or validation ids differ from the frozen plan for fit {spec.fit_id}")
    records: list[dict] = []
    references: list[dict] = []
    store = context.project.pair_store

    def resolve(subset: pd.DataFrame) -> PairArtifact:
        artifact = artifact_for(subset, spec, store)
        records.append(recorded_artifact(artifact, store))
        references.append(registered_pairs(context, artifact))
        if context.authorization is not None and records != fit["pair_artifacts"][: len(records)]:
            raise PreflightError(f"Pair artifacts differ from the frozen plan for fit {spec.fit_id}")
        return artifact

    artifact = resolve(train) if spec.strategy in PAIR_STRATEGIES else None
    static = artifact.tables[0] if artifact is not None else None

    def rebuild(subset: pd.DataFrame) -> pd.DataFrame:
        return resolve(subset).tables[0]

    if spec.is_transformer:
        tables = artifact.tables if artifact is not None and spec.strategy == "random_dynamic" else static
        trained = train_transformer_run(spec, train, validation, tables, progress, context.device)
    else:
        trained = train_baseline_run(spec, train, static, rebuild if artifact is not None else None)
    if context.authorization is not None and records != fit["pair_artifacts"]:
        raise PreflightError(f"The fit did not consume all planned pair artifacts: {spec.fit_id}")

    validation_predictions, elapsed = timed_prediction(trained.predict, validation)
    times = {"validation": elapsed}
    official = context.authorization is not None
    threshold = fit_threshold(validation_predictions) if official else None
    held_out = prediction_bytes(validation_predictions) if official else None
    shared = {
        **spec.resolved(),
        **trained.record,
        "fit_id": spec.fit_id,
        "settings_sha256": fit["settings_sha256"],
        "deterministic": fit["deterministic"],
        "seed_dependent": spec.seed_dependent,
        "commit": commit,
        "train_examples": len(train),
        "train_groups": int(train["group_id"].nunique()),
        "validation_examples": len(validation),
        "nominal_fraction": spec.fraction,
        "effective_fraction": float(train["group_id"].nunique() / all_train["group_id"].nunique()),
        "effective_example_fraction": len(train) / len(all_train),
        "train_ids": train_ref,
        "validation_ids": validation_ref,
        "pairs_sha256": artifact.sha256 if artifact else None,
        "pair_tables": references,
        "pair_artifacts": records,
        "pair_parameters": artifact.record if artifact else None,
        "pairs_per_epoch": [len(table) for table in artifact.tables] if artifact else [],
        "evaluation_split": "test" if official else "validation",
        "threshold": {"procedure": THRESHOLD_PROCEDURE, "value": threshold} if official else None,
        "validation_predictions_sha256": bytes_sha256(held_out) if held_out is not None else None,
    }
    outcomes = []
    for target in targets:
        identity = target["identity"]
        corpus = identity["corpus"]
        predictions = validation_predictions
        if official:
            frame = model_frame(access.load_test(context.project, corpus, context.authorization), spec.lowercase)
            predictions, times[corpus] = timed_prediction(trained.predict, frame)
        evaluated = rows_signature(predictions)
        if evaluated != target["rows_sha256"]:
            raise PreflightError(f"Evaluated rows differ from the planned set for {corpus}")
        subsets = evaluation_subsets(
            context.project, corpus, predictions, target["corpus_sha256"][corpus]["manifest_sha256"]
        )
        config = {
            **shared,
            "mode": context.mode,
            "fingerprint": target["fingerprint"],
            "corpus_sha256": target["corpus_sha256"],
            "source_sha256": target["source_sha256"],
            "evaluation_examples": len(predictions),
            "evaluation_ids_sha256": evaluated,
            "evaluation_subsets": subsets,
        }
        if target["kind"] == "external":
            config["trained_on"] = spec.corpus
        outcomes.append(
            Outcome(identity, config, metrics_for(predictions, threshold, subsets), predictions, trained.history, {})
        )
    runtime = {
        **trained.runtime,
        "total_seconds": time.perf_counter() - started,
        "peak_ram_bytes": peak_ram_bytes(),
        "inference_seconds": times,
        "libraries": library_versions(),
        "commit": commit,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
    }
    if context.device == "gpu":
        runtime["peak_vram_bytes"] = max(runtime["peak_vram_bytes"], peak_vram_bytes(torch.device("cuda")))
    for outcome in outcomes:
        outcome.runtime = runtime
    return outcomes, held_out

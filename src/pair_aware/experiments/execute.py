import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

from pair_aware.baselines import PAIRWISE, train_baseline
from pair_aware.evaluation import evaluate, fit_threshold
from pair_aware.experiments import access
from pair_aware.experiments.hashing import library_versions
from pair_aware.experiments.inputs import PairSet, lowercased, make_pairs, training_subset
from pair_aware.experiments.matrix import RunSpec
from pair_aware.experiments.project import Project
from pair_aware.results.layout import FITTED
from pair_aware.training import TrainingConfig, train_classifier
from pair_aware.training.resources import peak_ram_bytes, reset_peaks


@dataclass
class Context:
    project: Project
    cache_dir: Path
    authorization: access.Authorization | None = None
    fitted: tuple = field(default=(None, None))


@dataclass
class Trained:
    predict: object
    history: list | None
    record: dict
    runtime: dict


@dataclass
class Outcome:
    identity: dict
    config: dict
    metrics: dict
    predictions: pd.DataFrame
    history: list | None
    runtime: dict


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def prediction_table(frame: pd.DataFrame, scores, probabilities) -> pd.DataFrame:
    table = frame[["example_id", "pair_id", "label"]].reset_index(drop=True)
    return table.assign(score=scores, probability=probabilities)


def fit_key(spec: RunSpec) -> str:
    values = spec.resolved()
    values["identity"] = {key: value for key, value in values["identity"].items() if key != "seed"}
    return repr(values)


def fit_baseline(context: Context, spec: RunSpec, train, validation, pair_set: PairSet):
    key = None if spec.seed_dependent else fit_key(spec)
    if key is not None and context.fitted[0] == key:
        return context.fitted[1], True
    pairs = pair_set.pairs if spec.baseline in PAIRWISE else None
    model = train_baseline(spec.baseline, train, validation, pairs, spec.seed, spec.settings)
    context.fitted = (key, model)
    return model, False


def train_baseline_run(context: Context, spec: RunSpec, train, validation, pair_set: PairSet) -> Trained:
    reset_peaks(torch.device("cpu"))
    started = time.perf_counter()
    model, reused = fit_baseline(context, spec, train, validation, pair_set)

    def predict(frame: pd.DataFrame) -> pd.DataFrame:
        texts = frame["text"].tolist()
        return prediction_table(frame, model.score(texts), model.probability(texts))

    runtime = {
        "train_seconds": time.perf_counter() - started,
        "validation_seconds": 0.0,
        "optimizer_steps": None,
        "examples_processed": len(train),
        "best_epoch": None,
        "peak_vram_bytes": 0,
        "device": "cpu",
        "reused_fit": reused,
    }
    return Trained(predict, None, {}, runtime)


def device_name() -> str:
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def train_transformer_run(spec: RunSpec, train, validation, pair_set: PairSet) -> Trained:
    result = train_classifier(TrainingConfig(**spec.settings), train, validation, pair_set.pairs)

    def predict(frame: pd.DataFrame) -> pd.DataFrame:
        predictions = result.predict(frame["text"].tolist())
        return prediction_table(frame, predictions.scores, predictions.probabilities)

    runtime = {
        "train_seconds": result.train_seconds,
        "validation_seconds": result.validation_seconds,
        "optimizer_steps": result.optimizer_steps,
        "examples_processed": result.examples_processed,
        "best_epoch": result.best_epoch,
        "peak_vram_bytes": result.peak_vram_bytes,
        "device": device_name(),
        "reused_fit": False,
    }
    return Trained(predict, result.history, {"best_epoch": result.best_epoch}, runtime)


def metrics_for(predictions: pd.DataFrame, threshold: float | None) -> dict:
    metrics = evaluate(predictions)
    if threshold is not None:
        metrics[FITTED] = {"threshold": threshold, **evaluate(predictions, threshold)}
    return metrics


def evaluation_frames(context: Context, spec: RunSpec, validation: pd.DataFrame) -> list[tuple]:
    if context.authorization is None:
        return [(spec.corpus, spec.language, validation)]
    targets = (*spec.external, (spec.corpus, spec.language))
    return [
        (corpus, language, lowercased(access.load_test(context.project, corpus, context.authorization), spec.lowercase))
        for corpus, language in targets
    ]


def execute(context: Context, spec: RunSpec, records: dict, commit: str | None) -> list[Outcome]:
    started_utc, started = utc_now(), time.perf_counter()
    train, validation = access.load_development(context.project, spec.corpus)
    train = training_subset(train, spec)
    validation = lowercased(validation, spec.lowercase)
    pair_set = make_pairs(train, spec, context.cache_dir)
    if spec.is_transformer:
        trained = train_transformer_run(spec, train, validation, pair_set)
    else:
        trained = train_baseline_run(context, spec, train, validation, pair_set)
    official = context.authorization is not None
    threshold = fit_threshold(trained.predict(validation)) if official else None
    evaluated = [
        (corpus, language, trained.predict(frame))
        for corpus, language, frame in evaluation_frames(context, spec, validation)
    ]
    finished = time.perf_counter()
    runtime = {
        **trained.runtime,
        "total_seconds": finished - started,
        "peak_ram_bytes": peak_ram_bytes(),
        "libraries": library_versions(),
        "commit": commit,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
    }
    shared = {
        **spec.resolved(),
        **pair_set.record,
        **trained.record,
        "seed_dependent": spec.seed_dependent,
        "commit": commit,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "evaluation_split": "test" if official else "validation",
    }
    return [
        Outcome(
            identity=spec.identity(corpus, language),
            config={**shared, **records[corpus], **({"trained_on": spec.corpus} if corpus != spec.corpus else {})},
            metrics=metrics_for(predictions, threshold),
            predictions=predictions,
            history=trained.history,
            runtime=runtime,
        )
        for corpus, language, predictions in evaluated
    ]

import logging
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import count, islice

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from pair_aware.models import Classifier, load_classifier, load_tokenizer
from pair_aware.pairing import PAIR_STRATEGIES
from pair_aware.schema import NEGATIVE, POSITIVE, require_split
from pair_aware.training.config import TrainingConfig
from pair_aware.training.data import (
    Encoding,
    balanced_positions,
    chunk,
    collate,
    epoch_batches,
    pair_positions,
    tokenize,
)
from pair_aware.training.inference import (
    Predictions,
    autocast_context,
    predict_logits,
    to_predictions,
)
from pair_aware.training.reproducibility import enable_determinism, seed_everything
from pair_aware.training.resources import (
    peak_ram_bytes,
    peak_vram_bytes,
    release_memory,
    reset_peaks,
)

logger = logging.getLogger(__name__)
PairTables = pd.DataFrame | list[pd.DataFrame] | None
ProgressCallback = Callable[[dict], None]


@dataclass
class _Progress:
    callback: ProgressCallback | None
    epochs: int
    steps: int
    device: torch.device
    step: int = 0
    epoch: int = 0

    def emit(self, phase: str) -> None:
        if self.callback is None:
            return
        event = {
            "phase": phase,
            "epoch": self.epoch,
            "epochs": self.epochs,
            "step": self.step,
            "steps": self.steps,
        }
        python_state, numpy_state = random.getstate(), np.random.get_state()
        devices = [self.device] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                self.callback(event)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


@dataclass
class TrainingResult:
    config: TrainingConfig
    model: Classifier
    tokenizer: PreTrainedTokenizerBase
    history: list[dict]
    best_epoch: int
    total_seconds: float
    train_seconds: float
    validation_seconds: float
    optimizer_steps: int
    examples_processed: int
    optimizer_steps_at_best: int
    examples_at_best: int
    tokens_processed: int
    padded_tokens_processed: int
    peak_vram_bytes: int
    peak_ram_bytes: int

    def predict(self, texts: list[str]) -> Predictions:
        encodings = tokenize(self.tokenizer, list(texts), self.config.max_length)
        self.model.to(_default_device())
        try:
            logits = predict_logits(
                self.model,
                encodings,
                self.tokenizer.pad_token_id,
                self.config.eval_texts_per_batch,
            )
        finally:
            self.model.to("cpu")
            release_memory()
        return to_predictions(logits)


@dataclass
class _Data:
    encodings: list[Encoding]
    labels: torch.Tensor
    pairs: list[list[tuple[int, int]]] | None
    classes: tuple[list[int], list[int]] | None
    validation_encodings: list[Encoding]
    validation_labels: torch.Tensor


def train_classifier(
    config: TrainingConfig,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: PairTables,
    on_progress: ProgressCallback | None = None,
) -> TrainingResult:
    started = time.perf_counter()
    _validate_inputs(config, train, validation, pairs)
    device = _default_device()
    reset_peaks(device)
    enable_determinism()
    model = build_model(config)
    tokenizer = load_tokenizer(config.model, config.revision)
    data = _prepare_data(config, tokenizer, train, validation, pairs)
    try:
        model.to(device)
        history, best_epoch, best_state = _fit(config, model, data, tokenizer.pad_token_id, on_progress)
        model.load_state_dict(best_state)
        vram = peak_vram_bytes(device)
    finally:
        model.to("cpu")
        model.zero_grad(set_to_none=True)
        release_memory()
    return TrainingResult(
        config=config,
        model=model.eval(),
        tokenizer=tokenizer,
        history=history,
        best_epoch=best_epoch,
        total_seconds=time.perf_counter() - started,
        train_seconds=sum(row["train_seconds"] for row in history),
        validation_seconds=sum(row["validation_seconds"] for row in history),
        optimizer_steps=sum(row["optimizer_steps"] for row in history),
        examples_processed=sum(row["examples"] for row in history),
        optimizer_steps_at_best=sum(row["optimizer_steps"] for row in history[:best_epoch]),
        examples_at_best=sum(row["examples"] for row in history[:best_epoch]),
        tokens_processed=sum(row["tokens"] for row in history),
        padded_tokens_processed=sum(row["padded_tokens"] for row in history),
        peak_vram_bytes=vram,
        peak_ram_bytes=peak_ram_bytes(),
    )


def build_model(config: TrainingConfig) -> Classifier:
    seed_everything(config.seed)
    model = load_classifier(config.model, config.revision)
    model.initialize_head(config.seed)
    seed_everything(config.seed)
    return model


def updates_per_epoch(texts: int, config: TrainingConfig) -> int:
    batches = math.ceil(texts / config.texts_per_batch)
    return math.ceil(batches / config.gradient_accumulation)


def updates_per_round(texts: int, config: TrainingConfig) -> int:
    return updates_per_epoch(texts, config) if config.updates is None else config.updates // config.epochs


def is_better(candidate: dict, best: dict | None) -> bool:
    if best is None:
        return True
    if "validation_loss" in candidate:
        return candidate["validation_loss"] < best["validation_loss"]
    return (candidate["validation_macro_f1"], -candidate["validation_ce"]) > (
        best["validation_macro_f1"],
        -best["validation_ce"],
    )


def parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    normalization = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, torch.nn.LayerNorm)
        for parameter in module.parameters(recurse=False)
    }
    decayed: list[torch.nn.Parameter] = []
    plain: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        excluded = name.endswith("bias") or id(parameter) in normalization
        (plain if excluded else decayed).append(parameter)
    return [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _validate_inputs(
    config: TrainingConfig,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: PairTables,
) -> None:
    if train.empty or validation.empty:
        raise ValueError("Train and validation must not be empty")
    for frame, split in ((train, "train"), (validation, "validation")):
        if "split" not in frame.columns:
            raise ValueError(f"Expected only {split} examples")
        require_split(frame, split)
        if not frame["label"].isin((NEGATIVE, POSITIVE)).all():
            raise ValueError("Labels must be 0 or 1")
    if train["example_id"].duplicated().any():
        raise ValueError("Duplicated example_id in training frame")
    if config.strategy == "random_dynamic":
        if (
            not isinstance(pairs, list)
            or len(pairs) != config.epochs
            or any(not isinstance(table, pd.DataFrame) for table in pairs)
        ):
            raise ValueError("Random dynamic pairing requires one table per epoch")
    elif config.strategy in PAIR_STRATEGIES:
        if not isinstance(pairs, pd.DataFrame):
            raise ValueError("Static pairing requires one pair table")
    elif pairs is not None:
        raise ValueError("This strategy does not use pair tables")


def _prepare_data(
    config: TrainingConfig,
    tokenizer: PreTrainedTokenizerBase,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: PairTables,
) -> _Data:
    ordered = train.sort_values("example_id", kind="stable").reset_index(drop=True)
    labels = torch.tensor(ordered["label"].tolist(), dtype=torch.long)
    tables = [pairs] if isinstance(pairs, pd.DataFrame) else pairs
    return _Data(
        encodings=tokenize(tokenizer, ordered["text"].tolist(), config.max_length),
        labels=labels,
        pairs=None if tables is None else [pair_positions(ordered, table) for table in tables],
        classes=balanced_positions(labels) if config.strategy == "balanced" else None,
        validation_encodings=tokenize(tokenizer, validation["text"].tolist(), config.max_length),
        validation_labels=torch.tensor(validation["label"].tolist(), dtype=torch.long),
    )


def _update_batches(config: TrainingConfig, data: _Data, generator: torch.Generator) -> Iterator[list[list[int]]]:
    for index in count():
        table = index if config.strategy == "random_dynamic" else 0
        pairs = None if data.pairs is None else data.pairs[table]
        batches = epoch_batches(len(data.encodings), pairs, config.texts_per_batch, generator, data.classes)
        yield from chunk(batches, config.gradient_accumulation)


def _fit(
    config: TrainingConfig,
    model: Classifier,
    data: _Data,
    pad_token_id: int,
    on_progress: ProgressCallback | None,
) -> tuple[list[dict], int, dict]:
    optimizer = torch.optim.AdamW(parameter_groups(model, config.weight_decay), lr=config.learning_rate)
    round_updates = updates_per_round(len(data.encodings), config)
    total_updates = config.epochs * round_updates
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * config.warmup_ratio), total_updates)
    updates = _update_batches(config, data, torch.Generator().manual_seed(config.seed))
    progress = _Progress(on_progress, config.epochs, total_updates, next(model.parameters()).device)
    history: list[dict] = []
    best_row: dict | None = None
    best_state: dict | None = None
    for epoch in range(1, config.epochs + 1):
        progress.epoch = epoch
        row = {"epoch": epoch}
        groups = islice(updates, round_updates)
        row |= _train_epoch(config, model, data, pad_token_id, optimizer, scheduler, groups, progress)
        progress.emit("validation")
        row |= _validate(config, model, data, pad_token_id)
        history.append(row)
        _log_epoch(config, row)
        if is_better(row, best_row):
            best_row, best_state = row, _cpu_state(model)
        elif config.patience is not None and best_row is not None and epoch - best_row["epoch"] >= config.patience:
            break
    assert best_row is not None and best_state is not None
    return history, best_row["epoch"], best_state


def _train_epoch(
    config: TrainingConfig,
    model: Classifier,
    data: _Data,
    pad_token_id: int,
    optimizer: torch.optim.Optimizer,
    scheduler,
    groups: Iterator[list[list[int]]],
    progress: _Progress,
) -> dict:
    started = time.perf_counter()
    model.train()
    sums = torch.zeros(3, dtype=torch.float64)
    examples = 0
    steps = 0
    tokens, padded_tokens = 0, 0
    for group in groups:
        group_size = sum(len(batch) for batch in group)
        optimizer.zero_grad(set_to_none=True)
        for batch in group:
            losses, real, padded = _backward(config, model, data, pad_token_id, batch, len(batch) / group_size)
            sums += losses * len(batch)
            examples += len(batch)
            tokens += real
            padded_tokens += padded
        _step(config, model, optimizer, scheduler)
        steps += 1
        progress.step += 1
        progress.emit("train")
    total, ce, relation = (sums / examples).tolist()
    return {
        "train_loss": total,
        "train_ce": ce,
        "train_relation": relation,
        "learning_rate": scheduler.get_last_lr()[0],
        "optimizer_steps": steps,
        "examples": examples,
        "tokens": tokens,
        "padded_tokens": padded_tokens,
        "train_seconds": time.perf_counter() - started,
    }


def _backward(
    config: TrainingConfig,
    model: Classifier,
    data: _Data,
    pad_token_id: int,
    batch: list[int],
    weight: float,
) -> tuple[torch.Tensor, int, int]:
    device = next(model.parameters()).device
    encodings = [data.encodings[i] for i in batch]
    inputs = collate(encodings, pad_token_id, device)
    tokens = sum(sum(encoding["attention_mask"]) for encoding in encodings)
    padded_tokens = inputs["input_ids"].numel() - tokens
    labels = data.labels[batch].to(device)
    with autocast_context(device, config.precision):
        output = model(**inputs)
        losses = config.build_objective()(output.logits, labels, output.embedding)
    values = torch.stack(list(losses)).detach().double().cpu()
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite training loss")
    (losses.total * weight).backward()
    return values, tokens, padded_tokens


def _step(
    config: TrainingConfig,
    model: Classifier,
    optimizer: torch.optim.Optimizer,
    scheduler,
) -> None:
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite gradient norm")
    optimizer.step()
    scheduler.step()


def _validate(config: TrainingConfig, model: Classifier, data: _Data, pad_token_id: int) -> dict:
    started = time.perf_counter()
    logits = predict_logits(
        model,
        data.validation_encodings,
        pad_token_id,
        config.eval_texts_per_batch,
    )
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite validation logits")
    predicted = (to_predictions(logits).scores > 0).astype(int)
    macro_f1 = f1_score(
        data.validation_labels.numpy(),
        predicted,
        labels=[NEGATIVE, POSITIVE],
        average="macro",
        zero_division=0,
    )
    measured = {
        "validation_macro_f1": float(macro_f1),
        "validation_ce": F.cross_entropy(logits, data.validation_labels).item(),
    }
    if config.selection == "loss":
        measured["validation_loss"] = _validation_loss(config, model, data, pad_token_id)
    return {**measured, "validation_seconds": time.perf_counter() - started}


@torch.inference_mode()
def _validation_loss(config: TrainingConfig, model: Classifier, data: _Data, pad_token_id: int) -> float:
    device = next(model.parameters()).device
    objective = config.build_objective()
    totals = []
    for batch in chunk(list(range(len(data.validation_encodings))), config.texts_per_batch):
        output = model(**collate([data.validation_encodings[i] for i in batch], pad_token_id, device))
        totals.append(objective(output.logits, data.validation_labels[batch].to(device), output.embedding).total.item())
    average = math.fsum(totals) / len(totals)
    if not math.isfinite(average):
        raise FloatingPointError("Non-finite validation loss")
    return average


def _log_epoch(config: TrainingConfig, row: dict) -> None:
    logger.info(
        "strategy=%s objective=%s seed=%d epoch=%d/%d loss=%.4f ce=%.4f relation=%.4f "
        "val_macro_f1=%.4f val_ce=%.4f seconds=%.1f",
        config.strategy,
        config.objective,
        config.seed,
        row["epoch"],
        config.epochs,
        row["train_loss"],
        row["train_ce"],
        row["train_relation"],
        row["validation_macro_f1"],
        row["validation_ce"],
        row["train_seconds"] + row["validation_seconds"],
    )


def _cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}

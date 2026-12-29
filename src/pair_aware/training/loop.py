import logging
import math
import time
from dataclasses import dataclass

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import get_linear_schedule_with_warmup

from pair_aware.models import Classifier, load_classifier, load_tokenizer
from pair_aware.schema import NEGATIVE, POSITIVE
from pair_aware.training.config import TrainingConfig
from pair_aware.training.data import (
    Encoding,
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


@dataclass
class TrainingResult:
    config: TrainingConfig
    model: Classifier
    tokenizer: object
    history: list[dict]
    best_epoch: int
    total_seconds: float
    train_seconds: float
    validation_seconds: float
    optimizer_steps: int
    examples_processed: int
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
    pairs: list[tuple[int, int]] | None
    validation_encodings: list[Encoding]
    validation_labels: torch.Tensor


def train_classifier(
    config: TrainingConfig,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: pd.DataFrame | None,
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
        history, best_epoch, best_state = _fit(config, model, data, tokenizer.pad_token_id)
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


def is_better(candidate: dict, best: dict | None) -> bool:
    if best is None:
        return True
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
    decayed, plain = [], []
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
    pairs: pd.DataFrame | None,
) -> None:
    if train.empty or validation.empty:
        raise ValueError("Train and validation must not be empty")
    for frame in (train, validation):
        if "split" in frame.columns and (frame["split"] == "test").any():
            raise ValueError("Test data must not reach training")
        if not frame["label"].isin((NEGATIVE, POSITIVE)).all():
            raise ValueError("Labels must be 0 or 1")
    if train["example_id"].duplicated().any():
        raise ValueError("Duplicated example_id in training frame")
    if (pairs is None) != (config.strategy == "individual"):
        raise ValueError("Pairs are required by pair strategies and only by them")


def _prepare_data(
    config: TrainingConfig,
    tokenizer,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pairs: pd.DataFrame | None,
) -> _Data:
    ordered = train.sort_values("example_id", kind="stable").reset_index(drop=True)
    return _Data(
        encodings=tokenize(tokenizer, ordered["text"].tolist(), config.max_length),
        labels=torch.tensor(ordered["label"].tolist(), dtype=torch.long),
        pairs=None if pairs is None else pair_positions(ordered, pairs),
        validation_encodings=tokenize(
            tokenizer, validation["text"].tolist(), config.max_length
        ),
        validation_labels=torch.tensor(validation["label"].tolist(), dtype=torch.long),
    )


def _fit(
    config: TrainingConfig, model: Classifier, data: _Data, pad_token_id: int
) -> tuple[list[dict], int, dict]:
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay), lr=config.learning_rate
    )
    total_updates = config.epochs * updates_per_epoch(len(data.encodings), config)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_updates * config.warmup_ratio), total_updates
    )
    generator = torch.Generator().manual_seed(config.seed)
    history: list[dict] = []
    best_row, best_state = None, None
    for epoch in range(1, config.epochs + 1):
        row = {"epoch": epoch}
        row |= _train_epoch(
            config, model, data, pad_token_id, optimizer, scheduler, generator
        )
        row |= _validate(config, model, data, pad_token_id)
        history.append(row)
        _log_epoch(config, row)
        if is_better(row, best_row):
            best_row, best_state = row, _cpu_state(model)
    return history, best_row["epoch"], best_state


def _train_epoch(
    config: TrainingConfig,
    model: Classifier,
    data: _Data,
    pad_token_id: int,
    optimizer: torch.optim.Optimizer,
    scheduler,
    generator: torch.Generator,
) -> dict:
    started = time.perf_counter()
    model.train()
    batches = epoch_batches(
        len(data.encodings), data.pairs, config.texts_per_batch, generator
    )
    sums = torch.zeros(3, dtype=torch.float64)
    examples = 0
    steps = 0
    for group in chunk(batches, config.gradient_accumulation):
        group_size = sum(len(batch) for batch in group)
        optimizer.zero_grad(set_to_none=True)
        for batch in group:
            losses = _backward(
                config, model, data, pad_token_id, batch, len(batch) / group_size
            )
            sums += losses * len(batch)
            examples += len(batch)
        _step(config, model, optimizer, scheduler)
        steps += 1
    total, ce, relation = (sums / examples).tolist()
    return {
        "train_loss": total,
        "train_ce": ce,
        "train_relation": relation,
        "learning_rate": scheduler.get_last_lr()[0],
        "optimizer_steps": steps,
        "examples": examples,
        "train_seconds": time.perf_counter() - started,
    }


def _backward(
    config: TrainingConfig,
    model: Classifier,
    data: _Data,
    pad_token_id: int,
    batch: list[int],
    weight: float,
) -> torch.Tensor:
    device = next(model.parameters()).device
    inputs = collate([data.encodings[i] for i in batch], pad_token_id, device)
    labels = data.labels[batch].to(device)
    with autocast_context(device, config.precision):
        output = model(**inputs)
        losses = config.build_objective()(output.logits, labels, output.embedding)
    values = torch.stack(list(losses)).detach().double().cpu()
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite training loss")
    (losses.total * weight).backward()
    return values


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


def _validate(
    config: TrainingConfig, model: Classifier, data: _Data, pad_token_id: int
) -> dict:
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
    return {
        "validation_macro_f1": float(macro_f1),
        "validation_ce": F.cross_entropy(logits, data.validation_labels).item(),
        "validation_seconds": time.perf_counter() - started,
    }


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
    return {
        key: value.detach().to("cpu", copy=True)
        for key, value in model.state_dict().items()
    }

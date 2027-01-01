import random

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from pair_aware.models import Classifier
from pair_aware.pairing import build_epoch_pairs, build_pairs, select_fraction
from pair_aware.training import TrainingConfig, loop, train_classifier
from pair_aware.training.config import STRATEGIES
from pair_aware.training.data import balanced_positions, epoch_batches, pair_positions

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "x", "y", "z"]
VOCABULARY = {word: index for index, word in enumerate(WORDS)}


def tiny_classifier(name, revision):
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    return Classifier(BertModel(config, add_pooling_layer=False))


@pytest.fixture(autouse=True)
def tiny_model(monkeypatch):
    monkeypatch.setattr(loop, "load_classifier", tiny_classifier)
    monkeypatch.setattr(loop, "load_tokenizer", lambda name, revision: BertTokenizer(vocab=VOCABULARY))


def make_frame(pairs, split="train"):
    generator = np.random.default_rng(0)
    rows = []
    for pair in range(pairs):
        filler = generator.choice(["x", "y", "z"], size=1 + pair % 5)
        for label, word in ((1, "good"), (0, "bad")):
            rows.append(
                {
                    "example_id": f"{split}{pair:03d}{label}",
                    "pair_id": f"{split}{pair:03d}",
                    "group_id": f"{split}{pair:03d}",
                    "text": " ".join([word, *filler]),
                    "label": label,
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


TRAIN = make_frame(20)
VALIDATION = make_frame(6, "validation")


def pairs_for(strategy, train=TRAIN, seed=13, epochs=2):
    if strategy in ("individual", "balanced"):
        return None
    if strategy == "random_dynamic":
        return build_epoch_pairs(train, seed, epochs)
    size = len(train) // 2
    similarity = np.random.default_rng(1).random((size, size)).astype(np.float32)
    return build_pairs(train, strategy, seed, similarity)


def make_config(strategy="real", **overrides):
    values = {
        "model": "tiny",
        "revision": None,
        "max_length": 12,
        "strategy": strategy,
        "seed": 13,
        "epochs": 2,
        "learning_rate": 1e-2,
        "precision": "fp32",
    }
    return TrainingConfig(**(values | overrides))


def run(strategy="real", train=TRAIN, on_progress=None, **overrides):
    config = make_config(strategy, **overrides)
    return train_classifier(
        config,
        train,
        VALIDATION,
        pairs_for(strategy, train, config.seed, config.epochs),
        on_progress,
    )


@pytest.mark.parametrize("pairs_count", [20, 8, 9, 3])
@pytest.mark.parametrize("strategy", STRATEGIES[1:])
def test_batches_use_every_text_once_with_equal_sizes(pairs_count, strategy):
    train = make_frame(pairs_count)
    tables = pairs_for(strategy, train)
    if isinstance(tables, list):
        tables = tables[1]
    positions = None if tables is None else pair_positions(train, tables)
    classes = balanced_positions(torch.tensor(train["label"].tolist())) if strategy == "balanced" else None
    generator = torch.Generator().manual_seed(0)
    paired = epoch_batches(len(train), positions, 16, generator, classes)
    single = epoch_batches(len(train), None, 16, generator)
    assert [len(batch) for batch in paired] == [len(batch) for batch in single]
    for batches in (paired, single):
        assert sorted(sum(batches, [])) == list(range(len(train)))
    labels = train["label"].to_numpy()
    for batch in paired:
        half = len(batch) // 2
        assert labels[batch].tolist() == [1] * half + [0] * half


@pytest.mark.parametrize("fraction, accumulation", [(1.0, 1), (1.0, 2), (0.25, 1)])
def test_equal_updates_and_exposure_across_strategies(fraction, accumulation, monkeypatch):
    train = select_fraction(TRAIN, fraction, 13)
    results, schedules = [], []
    step = loop._step

    def track_step(config, model, optimizer, scheduler):
        schedules[-1].append(optimizer.param_groups[0]["lr"])
        step(config, model, optimizer, scheduler)

    monkeypatch.setattr(loop, "_step", track_step)
    for strategy in STRATEGIES:
        schedules.append([])
        results.append(run(strategy, train, gradient_accumulation=accumulation, warmup_ratio=0.4))
    assert all(schedule == schedules[0] for schedule in schedules)
    batches = -(-len(train) // 16)
    expected = 2 * -(-batches // accumulation)
    assert {result.optimizer_steps for result in results} == {expected}
    assert {result.examples_processed for result in results} == {2 * len(train)}


def test_initial_weights_are_identical_across_strategies():
    states = []
    for strategy in STRATEGIES:
        torch.rand(7)
        states.append(loop.build_model(make_config(strategy)).state_dict())
    for state in states[1:]:
        assert all(torch.equal(state[key], states[0][key]) for key in state)


@pytest.mark.parametrize(
    "strategy, objective",
    [(strategy, "contrastive") for strategy in STRATEGIES] + [("random", "margin")],
)
def test_same_seed_gives_identical_results(strategy, objective):
    first = run(strategy, objective=objective)
    torch.rand(11)
    second = run(strategy, objective=objective)
    timing = ("train_seconds", "validation_seconds")
    strip = [
        [{k: v for k, v in row.items() if k not in timing} for row in result.history] for result in (first, second)
    ]
    assert strip[0] == strip[1]
    texts = VALIDATION["text"].tolist()
    np.testing.assert_array_equal(first.predict(texts).scores, second.predict(texts).scores)


def test_training_learns_and_reports():
    result = run("real", make_frame(64), objective="logistic", epochs=8)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert result.best_epoch in range(1, 9)
    assert result.peak_ram_bytes > 0
    assert result.peak_vram_bytes == 0
    predictions = result.predict(["good x", "bad x"])
    assert predictions.scores.dtype == np.float64
    assert predictions.scores[0] > 0 > predictions.scores[1]
    np.testing.assert_allclose(predictions.probabilities, 1 / (1 + np.exp(-predictions.scores)))


def test_best_state_is_restored():
    result = run("real", epochs=3)
    best = result.history[result.best_epoch - 1]
    predicted = result.predict(VALIDATION["text"].tolist()).scores
    labels = torch.tensor(VALIDATION["label"].to_numpy())
    signed = torch.tensor(predicted) * (1 - 2 * labels)
    cross_entropy = torch.nn.functional.softplus(signed).mean().item()
    assert cross_entropy == pytest.approx(best["validation_ce"], abs=1e-6)


def test_single_text_inference_matches_batch_and_keeps_order():
    result = run("real")
    texts = ["good x y z x y", "bad", "good z", "bad x y"]
    together = result.predict(texts).scores
    alone = np.array([result.predict([text]).scores[0] for text in texts])
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_best_epoch_tie_rule():
    def row(f1, ce):
        return {"validation_macro_f1": f1, "validation_ce": ce}

    assert loop.is_better(row(0.5, 1.0), None)
    assert loop.is_better(row(0.6, 2.0), row(0.5, 1.0))
    assert loop.is_better(row(0.5, 0.9), row(0.5, 1.0))
    assert not loop.is_better(row(0.5, 1.0), row(0.5, 1.0))
    assert not loop.is_better(row(0.4, 0.1), row(0.5, 1.0))


def test_selection_by_loss_ignores_macro_f1():
    def row(f1, loss):
        return {"validation_macro_f1": f1, "validation_ce": 1.0, "validation_loss": loss}

    assert loop.is_better(row(0.4, 0.5), row(0.9, 0.6))
    assert not loop.is_better(row(0.9, 0.6), row(0.4, 0.6))


@pytest.mark.parametrize("objective", ["ce", "contrastive"])
def test_validation_loss_is_the_mean_objective_over_batches(objective):
    config = make_config("individual", objective=objective, selection="loss", ce_weight=0.3, epochs=2)
    result = train_classifier(config, TRAIN, VALIDATION, None)
    data = loop._prepare_data(config, result.tokenizer, TRAIN, VALIDATION, None)
    recorded = result.history[result.best_epoch - 1]["validation_loss"]
    assert recorded == min(row["validation_loss"] for row in result.history)
    assert loop._validation_loss(config, result.model, data, 0) == pytest.approx(recorded, abs=1e-6)
    if objective == "ce" and len(VALIDATION) % config.texts_per_batch == 0:
        assert recorded == pytest.approx(0.3 * result.history[result.best_epoch - 1]["validation_ce"], abs=1e-6)


def test_patience_stops_early_without_changing_the_schedule(monkeypatch):
    rows = iter([0.5, 0.4, 0.6, 0.45, 0.3, 0.2])
    original = loop._validate
    monkeypatch.setattr(loop, "_validate", lambda *a: {**original(*a), "validation_loss": next(rows)})
    config = make_config("individual", epochs=6, selection="loss", patience=2)
    stopped = train_classifier(config, TRAIN, VALIDATION, None)
    assert len(stopped.history) == 4 and stopped.best_epoch == 2
    monkeypatch.setattr(loop, "_validate", original)
    complete = train_classifier(make_config("individual", epochs=6), TRAIN, VALIDATION, None)
    for short, long in zip(stopped.history, complete.history):
        assert short["learning_rate"] == long["learning_rate"]
        assert short["train_loss"] == long["train_loss"]


@pytest.mark.parametrize(
    "changes",
    [
        {"selection": "accuracy"},
        {"patience": 0},
        {"contrast_set": "opposite"},
        {"strategy": "real", "objective": "margin", "selection": "loss"},
        {"objective": "contrastive", "contrast_set": "unknown"},
    ],
)
def test_invalid_selection_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        make_config(**{"strategy": "individual", **changes})


def test_non_finite_loss_raises(monkeypatch):
    def broken(name, revision):
        model = tiny_classifier(name, revision)
        model.initialize_head = lambda seed: None
        with torch.no_grad():
            model.head.bias.fill_(float("nan"))
        return model

    monkeypatch.setattr(loop, "load_classifier", broken)
    with pytest.raises(FloatingPointError):
        run("real")


def test_invalid_inputs_are_rejected():
    config = make_config("real")
    with pytest.raises(ValueError):
        train_classifier(config, TRAIN, VALIDATION, None)
    with pytest.raises(ValueError):
        train_classifier(config, TRAIN, VALIDATION, pairs_for("real").iloc[1:])
    with pytest.raises(ValueError):
        train_classifier(config, TRAIN, VALIDATION.assign(split="test"), pairs_for("real"))
    with pytest.raises(ValueError):
        make_config("individual", objective="margin")


def test_bf16_runs_on_cpu():
    result = run("real", objective="contrastive", precision="bf16", epochs=1)
    assert np.isfinite(result.predict(["good"]).scores).all()


def test_weight_decay_excludes_bias_and_layer_norm():
    model = tiny_classifier("tiny", None)
    decayed, plain = loop.parameter_groups(model, 0.01)
    assert all(parameter.ndim > 1 for parameter in decayed["params"])
    assert all(parameter.ndim == 1 for parameter in plain["params"])


def test_inference_encoder_runs_in_full_precision_after_bf16_training():
    result = run("real", precision="bf16", epochs=1)
    observed = []
    layer = result.model.encoder.encoder.layer[0].attention.self.query
    layer.register_forward_hook(lambda module, inputs, output: observed.append(output.dtype))
    result.predict(VALIDATION["text"].tolist())
    assert observed and set(observed) == {torch.float32}


def test_training_rejects_misplaced_splits():
    misplaced = TRAIN.assign(split="validation")
    with pytest.raises(ValueError, match="Expected only train"):
        train_classifier(make_config("individual"), misplaced, VALIDATION, None)
    with pytest.raises(ValueError, match="Expected only validation"):
        train_classifier(make_config("individual"), TRAIN, VALIDATION.assign(split="test"), None)


def test_head_is_full_precision_under_autocast():
    model = tiny_classifier("tiny", None)
    inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = model(**inputs)
    assert output.logits.dtype == torch.float32
    assert output.embedding.dtype == torch.float32


def test_balanced_shuffles_each_class_independently():
    positives = [0, 2, 4, 6, 8]
    negatives = [1, 3, 5, 7, 9]
    generator = torch.Generator().manual_seed(11)
    reference = torch.Generator().manual_seed(11)
    for _ in range(2):
        batches = epoch_batches(10, None, 4, generator, (positives, negatives))
        assert [len(batch) for batch in batches] == [4, 4, 2]
        assert [i for batch in batches for i in batch[: len(batch) // 2]] == [
            positives[i] for i in torch.randperm(5, generator=reference).tolist()
        ]
        assert [i for batch in batches for i in batch[len(batch) // 2 :]] == [
            negatives[i] for i in torch.randperm(5, generator=reference).tolist()
        ]


def test_dynamic_training_uses_epoch_tables_with_the_same_batch_order_as_static(monkeypatch):
    train = make_frame(9)
    used = []
    do_backward = loop._backward

    def track_batch(config, model, data, pad_token_id, batch, weight):
        used.append(batch)
        return do_backward(config, model, data, pad_token_id, batch, weight)

    monkeypatch.setattr(loop, "_backward", track_batch)
    run("random_dynamic", train, texts_per_batch=8)
    dynamic = used.copy()
    used.clear()
    run("random", train, texts_per_batch=8)
    assert len(dynamic) == len(used) == 6
    ordered = train.sort_values("example_id").reset_index(drop=True)
    tables = build_epoch_pairs(train, 13, 2)
    for index, (left, right) in enumerate(zip(dynamic, used, strict=True)):
        half = len(left) // 2
        assert left[:half] == right[:half]
        lookup = dict(pair_positions(ordered, tables[index // 3]))
        assert left[half:] == [lookup[position] for position in left[:half]]
    assert [len(batch) for batch in dynamic] == [8, 8, 2] * 2


def test_accounting_counts_real_tokens_and_padding_only_across_training(monkeypatch):
    train = make_frame(3)
    monkeypatch.setattr(loop, "is_better", lambda candidate, best: best is None)
    result = run("real", train, epochs=3, texts_per_batch=4)
    positions = pair_positions(train.sort_values("example_id").reset_index(drop=True), pairs_for("real", train))
    generator = torch.Generator().manual_seed(13)
    lengths = [len(text.split()) + 2 for text in train.sort_values("example_id")["text"]]
    expected = []
    for _ in range(3):
        batches = epoch_batches(len(train), positions, 4, generator)
        expected.append(sum(max(lengths[i] for i in batch) * len(batch) for batch in batches) - sum(lengths))
    assert result.best_epoch == 1
    assert result.examples_at_best == 6
    assert result.optimizer_steps_at_best == 2
    assert result.examples_processed == 18
    assert result.optimizer_steps == 6
    assert result.tokens_processed == 3 * sum(lengths)
    assert result.padded_tokens_processed == sum(expected)
    assert [row["padded_tokens"] for row in result.history] == expected


def test_progress_reports_every_update_and_preserves_results():
    events = []

    def observe(event):
        events.append(event.copy())
        event["step"] = -1
        torch.rand(9)
        np.random.rand(9)
        random.random()

    train = make_frame(17)
    baseline = run("balanced", train, gradient_accumulation=2)
    observed = run("balanced", train, on_progress=observe, gradient_accumulation=2)
    assert events == [
        {"phase": phase, "epoch": epoch, "epochs": 2, "step": step, "steps": 4}
        for phase, epoch, step in [
            ("train", 1, 1),
            ("train", 1, 2),
            ("validation", 1, 2),
            ("train", 2, 3),
            ("train", 2, 4),
            ("validation", 2, 4),
        ]
    ]
    assert baseline.best_epoch == observed.best_epoch
    assert all(
        torch.equal(value, observed.model.state_dict()[key]) for key, value in baseline.model.state_dict().items()
    )


def test_progress_exception_is_propagated():
    error = RuntimeError("progress callback failed")

    def fail(event):
        raise error

    with pytest.raises(RuntimeError) as caught:
        run("balanced", make_frame(3), on_progress=fail)
    assert caught.value is error


@pytest.mark.parametrize("strategy", ["individual", "balanced"])
@pytest.mark.parametrize("objective", ["margin", "logistic"])
def test_rankers_require_partners(strategy, objective):
    with pytest.raises(ValueError, match="requires partners"):
        make_config(strategy, objective=objective)


def test_balanced_rejects_unequal_classes():
    with pytest.raises(ValueError, match="equal numbers"):
        run("balanced", TRAIN.iloc[1:])


@pytest.mark.parametrize("strategy", ["individual", "balanced", "real"])
def test_the_updates_of_the_default_epochs_give_identical_results(strategy):
    default = run(strategy, epochs=3)
    fixed = run(strategy, epochs=3, updates=default.optimizer_steps)
    timed = {"train_seconds", "validation_seconds"}
    assert [{k: v for k, v in row.items() if k not in timed} for row in default.history] == [
        {k: v for k, v in row.items() if k not in timed} for row in fixed.history
    ]
    texts = TRAIN["text"].tolist()
    assert np.array_equal(default.predict(texts).scores, fixed.predict(texts).scores)


def test_fixed_updates_continue_over_several_passes():
    per_pass = loop.updates_per_epoch(len(TRAIN), make_config())
    result = run("real", epochs=2, updates=6 * per_pass)
    assert [row["optimizer_steps"] for row in result.history] == [3 * per_pass] * 2
    assert result.examples_processed == 6 * len(TRAIN)
    assert result.history[-1]["learning_rate"] == 0


@pytest.mark.parametrize(("strategy", "updates"), [("real", 3), ("real", 0), ("random_dynamic", 4)])
def test_invalid_numbers_of_updates_are_rejected(strategy, updates):
    with pytest.raises(ValueError, match="updates"):
        make_config(strategy, epochs=2, updates=updates)

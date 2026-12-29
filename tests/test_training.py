import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from pair_aware.models import Classifier
from pair_aware.pairing import build_pairs, select_fraction
from pair_aware.training import TrainingConfig, loop, train_classifier
from pair_aware.training.data import epoch_batches, pair_positions

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "x", "y", "z"]
VOCABULARY = {word: index for index, word in enumerate(WORDS)}
STRATEGIES = ("individual", "random", "similarity", "real")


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
    monkeypatch.setattr(
        loop, "load_tokenizer", lambda name, revision: BertTokenizer(vocab=VOCABULARY)
    )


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


def pairs_for(strategy, train=TRAIN, seed=13):
    if strategy == "individual":
        return None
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


def run(strategy="real", train=TRAIN, **overrides):
    config = make_config(strategy, **overrides)
    return train_classifier(config, train, VALIDATION, pairs_for(strategy, train))


@pytest.mark.parametrize("pairs_count", [20, 8, 9, 3])
@pytest.mark.parametrize("strategy", STRATEGIES[1:])
def test_batches_use_every_text_once_with_equal_sizes(pairs_count, strategy):
    train = make_frame(pairs_count)
    positions = pair_positions(train, pairs_for(strategy, train))
    generator = torch.Generator().manual_seed(0)
    paired = epoch_batches(len(train), positions, 16, generator)
    single = epoch_batches(len(train), None, 16, generator)
    assert [len(batch) for batch in paired] == [len(batch) for batch in single]
    for batches in (paired, single):
        assert sorted(sum(batches, [])) == list(range(len(train)))
    labels = train["label"].to_numpy()
    for batch in paired:
        half = len(batch) // 2
        assert labels[batch].tolist() == [1] * half + [0] * half


@pytest.mark.parametrize("fraction, accumulation", [(1.0, 1), (1.0, 2), (0.25, 1)])
def test_equal_updates_and_exposure_across_strategies(fraction, accumulation):
    train = select_fraction(TRAIN, fraction, 13)
    results = [
        run(strategy, train, gradient_accumulation=accumulation)
        for strategy in STRATEGIES
    ]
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
    [("individual", "ce"), ("random", "margin"), ("real", "contrastive")],
)
def test_same_seed_gives_identical_results(strategy, objective):
    first = run(strategy, objective=objective)
    torch.rand(11)
    second = run(strategy, objective=objective)
    timing = ("train_seconds", "validation_seconds")
    strip = [
        [{k: v for k, v in row.items() if k not in timing} for row in result.history]
        for result in (first, second)
    ]
    assert strip[0] == strip[1]
    texts = VALIDATION["text"].tolist()
    np.testing.assert_array_equal(
        first.predict(texts).scores, second.predict(texts).scores
    )


def test_training_learns_and_reports():
    result = run("real", make_frame(64), objective="logistic", epochs=8)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert result.best_epoch in range(1, 9)
    assert result.peak_ram_bytes > 0
    assert result.peak_vram_bytes == 0
    predictions = result.predict(["good x", "bad x"])
    assert predictions.scores.dtype == np.float64
    assert predictions.scores[0] > 0 > predictions.scores[1]
    np.testing.assert_allclose(
        predictions.probabilities, 1 / (1 + np.exp(-predictions.scores))
    )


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
        train_classifier(
            config, TRAIN, VALIDATION.assign(split="test"), pairs_for("real")
        )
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

import numpy as np
import pandas as pd
import pytest

from pair_aware.baselines import CONVENTIONAL, PAIRWISE, train_baseline

PARAMS = {"stop_words": None, "rf_n_estimators": 20}


def corpus(size, seed):
    generator = np.random.default_rng(seed)
    words = [f"word{index}" for index in range(30)]
    rows = []
    for index in range(size):
        shared = " ".join(generator.choice(words, 4))
        for suffix, label, marker in (("p", 1, "funny joke"), ("n", 0, "plain fact")):
            rows.append((f"{seed}-{index}{suffix}", f"{index}", f"{index}", f"{shared} {marker}", label, "pt"))
    return pd.DataFrame(rows, columns=["example_id", "pair_id", "group_id", "text", "label", "language"])


def pair_frame(train, shift=0):
    positive = train[train["label"] == 1]["example_id"].to_numpy()
    negative = train[train["label"] == 0]["example_id"].to_numpy()
    return pd.DataFrame({"positive_id": positive, "negative_id": np.roll(negative, shift)})


@pytest.fixture(scope="module")
def data():
    return corpus(30, 1), corpus(8, 2)


@pytest.mark.parametrize("name", [*CONVENTIONAL, *PAIRWISE])
def test_learns_separable_task(data, name):
    train, held_out = data
    pairs = pair_frame(train, 1) if name in PAIRWISE else None
    model = train_baseline(name, train, held_out, pairs, 13, PARAMS)
    scores = model.score(held_out["text"])
    probability = model.probability(held_out["text"])
    assert ((scores > 0).astype(int) == held_out["label"]).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    assert probability[held_out["label"] == 1].min() > probability[held_out["label"] == 0].max()
    again = train_baseline(name, train, held_out, pairs, 13, PARAMS)
    np.testing.assert_allclose(scores, again.score(held_out["text"]))
    if not model.seed_dependent:
        other = train_baseline(name, train, held_out, pairs, 101, PARAMS)
        np.testing.assert_allclose(scores, other.score(held_out["text"]))
        np.testing.assert_allclose(probability, other.probability(held_out["text"]))


def test_seed_dependence_flags(data):
    train, held_out = data
    flags = {name: train_baseline(name, train, held_out, None, 13, PARAMS).seed_dependent for name in CONVENTIONAL}
    assert flags == {
        "tfidf_logreg": False,
        "tfidf_svm": False,
        "tfidf_random_forest": True,
        "tfidf_ensemble": True,
    }


@pytest.mark.parametrize("name", PAIRWISE)
def test_different_pairings_give_different_models(data, name):
    train, held_out = data
    first = train_baseline(name, train, held_out, pair_frame(train, 0), 13, PARAMS)
    second = train_baseline(name, train, held_out, pair_frame(train, 7), 13, PARAMS)
    assert not np.allclose(first.score(held_out["text"]), second.score(held_out["text"]))


@pytest.mark.parametrize("name", CONVENTIONAL)
def test_conventional_rejects_pairs(data, name):
    train, held_out = data
    with pytest.raises(ValueError):
        train_baseline(name, train, held_out, pair_frame(train), 13, PARAMS)


@pytest.mark.parametrize("name", PAIRWISE)
def test_pairwise_rejects_bad_pairs(data, name):
    train, held_out = data
    swapped = pair_frame(train).rename(columns={"positive_id": "negative_id", "negative_id": "positive_id"})
    repeated = pd.concat([pair_frame(train).head(1)] * len(pair_frame(train)), ignore_index=True)
    for pairs in (None, swapped, repeated, pair_frame(held_out)):
        with pytest.raises(ValueError):
            train_baseline(name, train, held_out, pairs, 13, PARAMS)


def test_vocabulary_comes_from_training_only(data):
    train, held_out = data
    validation = held_out.assign(text=held_out["text"] + " unseenvalidationword")
    model = train_baseline("tfidf_logreg", train, validation, None, 13, PARAMS)
    model.score(validation["text"])
    assert "unseenvalidationword" not in model.vectorizer.vocabulary_


def test_corpus_stopwords_by_default(data):
    train, held_out = data
    text = train.assign(text=train["text"] + " que para")
    model = train_baseline("tfidf_logreg", text, held_out, None, 13, None)
    assert "que" not in model.vectorizer.vocabulary_
    kept = train_baseline("tfidf_logreg", text, held_out, None, 13, PARAMS)
    assert "que" in kept.vectorizer.vocabulary_


def test_unknown_names_and_parameters(data):
    train, held_out = data
    with pytest.raises(ValueError):
        train_baseline("other", train, held_out, None, 13, PARAMS)
    with pytest.raises(ValueError):
        train_baseline("tfidf_logreg", train, held_out, None, 13, {"typo": 1})

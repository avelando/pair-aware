import json

import numpy as np
import pandas as pd
import pytest

from pair_aware.data import external, storage
from pair_aware.data.config import known_corpora, load_config
from pair_aware.data.storage import read_examples
from pair_aware.evaluation import evaluate

ENTRY = {
    "source": "s",
    "revision": "r",
    "licence": "l",
    "language": "en",
    "evaluation_for": "paradetox",
    "label_names": ["toxic", "neutral"],
    "text_column": "text",
    "label_column": "toxicity",
    "positive_from": 0.5,
    "negative_up_to": 0,
    "words": [2, 6],
    "texts_per_class": 20,
    "files": [{"name": "test.parquet"}],
}


def raw_texts(extra=()):
    rows = [(f"word{number} is entirely new", 0.9 if number % 2 else 0.0) for number in range(80)]
    return pd.DataFrame([*rows, *extra], columns=["text", "toxicity"])


def test_unclear_repeated_contradictory_and_long_texts_are_removed():
    extra = [
        ("in between score", 0.3),
        ("short", 0.0),
        ("one two three four five six seven", 0.7),
        ("Word1 is ENTIRELY new!", 0.8),
        ("both labels here", 0.0),
        ("Both labels here.", 1.0),
    ]
    frame, removed = external.candidates(raw_texts(extra), ENTRY)
    assert len(frame) == 80
    assert dict(removed) == {
        "without_clear_label": 1,
        "outside_length_limits": 2,
        "contradictory_labels": 2,
        "repeated_texts": 1,
    }
    assert (frame["label"] == (frame["row"] % 2)).all()


def test_drawing_is_balanced_reproducible_and_free_of_training_texts():
    frame, _ = external.candidates(raw_texts(), ENTRY)
    known = ["Word1 is entirely new.", "Word2 is entirely new."]
    chosen, overlap = external.draw(frame, 20, known)
    assert chosen["label"].value_counts().to_dict() == {0: 20, 1: 20}
    assert not {1, 2} & set(chosen["row"])
    assert set(overlap) == set(external.RULES)
    again, _ = external.draw(frame.sample(frac=1, random_state=3), 20, known)
    pd.testing.assert_frame_equal(chosen.reset_index(drop=True), again.reset_index(drop=True))
    with pytest.raises(ValueError, match="Fewer than 39"):
        external.draw(frame, 39, [f"word{number} is entirely new" for number in range(4)])


def test_written_set_has_no_pairs_and_a_complete_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "EVALUATION_DIR", tmp_path)
    monkeypatch.setattr(external, "ensure_raw", lambda entry, directory: {"test.parquet": "x"})
    monkeypatch.setattr(external.pd, "read_parquet", lambda path: raw_texts())
    development = pd.DataFrame({"text": ["something else"]})
    monkeypatch.setattr(external, "load_development", lambda name: (development, development))
    manifest = external.build("civil", ENTRY, tmp_path, tmp_path)
    frame = read_examples(tmp_path / "civil" / "test.jsonl")
    assert len(frame) == 40
    assert (frame["pair_id"] == frame["example_id"]).all()
    assert set(frame["label_name"][frame["label"] == 1]) == {"toxic"}
    assert manifest["counts"] == {"test": {"neutral": 20, "toxic": 20}}
    assert json.loads((tmp_path / "civil.json").read_text()) == manifest


def test_metrics_ignore_pairs_only_when_no_text_has_a_partner():
    scores = np.array([1.0, -1.0, 2.0, -2.0])
    frame = pd.DataFrame({"example_id": list("abcd"), "pair_id": list("abcd"), "label": [1, 0, 0, 1], "score": scores})
    frame["probability"] = 1 / (1 + np.exp(-scores))
    assert evaluate(frame)["accuracy"] == 0.5
    assert "n_pairs" not in evaluate(frame)
    with pytest.raises(ValueError, match="Pairs without exactly"):
        evaluate(frame.assign(pair_id=["a", "a", "c", "d"]))


def test_approved_sets_are_registered_for_their_corpora():
    config = load_config()
    known = known_corpora(config)
    assert {name: entry["evaluation_for"] for name, entry in config["external"].items()} == {
        "amazon_polarity": "imdb_cad",
        "civil_comments": "paradetox",
        "amazon_reviews": "imdb_cad",
        "yelp_reviews": "imdb_cad",
        "twitter_sentiment": "imdb_cad",
        "movie_sentences": "imdb_cad",
    }
    assert set(config["external"]) <= set(known)
    with pytest.raises(ValueError, match="different names"):
        known_corpora({**config, "external": {"fakebr": {}}})


def test_text_tables_keep_literal_missing_markers(tmp_path):
    (tmp_path / "test.csv").write_text('text,label\nNA,1\n"a, b",0\n')
    frame = external.read_raw(tmp_path / "test.csv")
    assert frame["text"].tolist() == ["NA", "a, b"] and frame["label"].tolist() == [1, 0]

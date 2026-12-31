import json

import numpy as np
import pandas as pd
import pytest

from pair_aware.analysis import surface_controls as controls
from pair_aware.analysis.surface import FEATURES, feature_table, surface_features
from pair_aware.data.storage import write_examples
from pair_aware.schema import Example


def test_features_equal_hand_counts():
    values = surface_features('Olá, Mundo!! 42 "BR"')
    assert values["words"] == 4
    assert values["commas"] == pytest.approx(1 / 4)
    assert values["exclamations"] == pytest.approx(2 / 4)
    assert values["quotes"] == pytest.approx(2 / 4)
    assert values["repeated_punctuation"] == pytest.approx(1 / 4)
    assert values["uppercase_words"] == pytest.approx(1 / 4)
    assert values["digit_share"] == pytest.approx(2 / 20)
    assert values["non_ascii_letter_share"] == pytest.approx(1 / 10)
    assert values["ends_without_punctuation"] == 1
    assert surface_features("Fim.”")["ends_with_period"] == 1


def test_features_ignore_which_words_are_used():
    first = surface_features("Gato come peixe, hoje.")
    assert first == surface_features("Dama vira santa, algo.") | {"distinct_words_share": 1.0}
    assert set(surface_features("")) == set(FEATURES)
    assert np.isfinite(feature_table(pd.Series(["", "a", "!!"])).to_numpy()).all()


def write_corpus(root, corpus, split, pairs, marked):
    generator = np.random.default_rng(len(split))
    rows = []
    for pair in range(pairs):
        for label in (1, 0):
            words = " ".join(generator.choice(["um", "dois", "seis"], 6))
            rows.append(
                Example(
                    f"{split}.{pair}.{label}",
                    corpus,
                    "pt",
                    "",
                    f"{split}.{pair}",
                    f"{split}.g{pair}",
                    "topic",
                    words + ("!" if marked and label else "."),
                    label,
                    str(label),
                    split,
                )
            )
    write_examples(rows, root / corpus / f"{split}.jsonl")


@pytest.mark.parametrize(("marked", "expected"), [(True, 1.0), (False, 0.5)])
def test_controls_find_only_shortcuts_that_exist(tmp_path, monkeypatch, marked, expected):
    monkeypatch.setattr(controls, "SEEDS", (13, 21))
    development, evaluation = tmp_path / "development", tmp_path / "evaluation"
    write_corpus(development, "fakebr", "train", 60, marked)
    write_corpus(development, "fakebr", "validation", 30, marked)
    options = ["--corpus", "fakebr", "--development", str(development), "--selection", str(tmp_path / "chosen")]
    options += ["--evaluation", str(evaluation), "--output", str(tmp_path / "out"), "--draws", "50"]
    controls.main(["select", *options])
    chosen = json.loads((tmp_path / "chosen" / "fakebr.json").read_text())
    assert len(chosen) == 15
    write_corpus(evaluation, "fakebr", "test", 60, marked)
    controls.main(["evaluate", *options])
    table = pd.read_csv(tmp_path / "out" / "surface_controls.csv").query("metric == 'accuracy' and features == 'all'")
    assert table["mean"].to_numpy() == pytest.approx(expected, abs=0.15)
    assert "text" not in table.columns


def test_lowercase_corpus_is_seen_as_models_read_it_and_in_original_case():
    read, original = controls.views(True)
    assert (read.prepare("Ab  C"), original.prepare("Ab  C")) == ("ab c", "Ab C")
    assert [view.name for view in controls.views(False)] == ["read_by_models"]

import json

import pandas as pd
import pytest

from pair_aware.data import analysis, reference
from pair_aware.data.clean import clean_pairs
from pair_aware.data.overlap import score_links
from pair_aware.data.readers import contrast_pair
from pair_aware.data.representation import tfidf_report, token_metrics, token_sequences
from pair_aware.data.storage import write_examples
from pair_aware.schema import Example, load_development


def example(identifier, split, text, label, pair_id="p"):
    return Example(identifier, "toy", "en", "", pair_id, pair_id, "counterfactual", text, label, str(label), split)


def test_analysis_requires_only_development_and_rejects_misfiled_rows(tmp_path, monkeypatch):
    root = tmp_path / "data/development"
    train, validation = (
        [
            example(f"{split}-p", split, "Same first", 1, split),
            example(f"{split}-n", split, "Same second", 0, split),
        ]
        for split in ("train", "validation")
    )
    write_examples(train, root / "toy/train.jsonl")
    write_examples(validation, root / "toy/validation.jsonl")
    monkeypatch.setattr(analysis, "load_config", lambda: {"corpora": {"toy": {}}})
    monkeypatch.setattr(analysis, "load_development", lambda corpus: load_development(corpus, root))
    monkeypatch.setattr(analysis, "ARTIFACTS_DIR", tmp_path / "artifacts")
    analysis.main(["--corpus", "toy"])
    report = json.loads((tmp_path / "artifacts/diagnostics/analysis/toy.json").read_text())
    assert report["rows"] == {"train": 2, "validation": 2}
    assert report["development"]["pair_member_similarity"]["word_jaccard_mean"] == 0.3333
    assert not (tmp_path / "data/evaluation").exists()
    assert not (tmp_path / "data/raw").exists()
    write_examples([example("wrong", "test", "misfiled", 1)], root / "toy/train.jsonl")
    with pytest.raises(ValueError, match="only train"):
        load_development("toy", root)


def test_reference_overlap_removes_the_whole_pair_for_each_rule(monkeypatch):
    near = "antidisestablishmentarianism" * 4
    passage = "winter fox spring river autumn lake"
    reference_texts = [
        "an exact original text",
        near,
        passage + " flower garden exotic mountains separate winding journey mysterious hill",
    ]
    monkeypatch.setattr(
        reference, "load_development", lambda _: (pd.DataFrame({"text": reference_texts}), pd.DataFrame())
    )
    pairs = [
        contrast_pair(i, {"Text": original, "Sentiment": "Positive"}, {"Text": edited, "Sentiment": "Negative"})
        for i, (original, edited) in enumerate(
            [
                ("An exact original text!", "first unrelated"),
                ("second unrelated", near + "x"),
                ("third unrelated", passage),
                ("safe original", "safe editing"),
            ],
            start=1,
        )
    ]
    cleaned, excluded = clean_pairs(pairs)
    kept, report = reference.exclude_reference_overlap(cleaned, "ref", excluded)
    assert [pair.key for pair in kept] == ["4"]
    assert report["pairs_by_rule"] == {"loose_key": 1, "near_duplicate": 2, "shared_passage": 1}
    assert report["max_containment"] == 1.0
    assert report["max_similarity"] == pytest.approx(1)
    assert excluded == {"overlaps_ref_development": 3}


def test_shared_passage_uses_shorter_shingle_set_and_inclusive_threshold():
    matches, maximum = score_links(
        ["one two three four five six", "one two three"],
        ["one two three four five new other"],
        passage=True,
    )
    assert matches == {(0, 0)}
    assert maximum == 0.5


def test_internal_test_overlap_is_recorded_by_member_role(monkeypatch):
    frame = pd.DataFrame({"example_id": ["original", "contrast"], "text": ["original version", "edited version"]})
    test = pd.DataFrame({"text": ["original version"], "split": ["test"]})
    monkeypatch.setattr(reference, "read_examples", lambda _: test)
    report, ids = reference.internal_test_overlap(frame, "reference", ["contrast"])
    assert ids == ["original"]
    assert report["members_by_role"]["original"]["loose_key"] == 1
    assert report["members_by_role"]["edited"]["any_rule"] == 0


def test_tokenizer_counts_pairs_tokens_lost_and_all_opposite_class_collisions():
    class ToyTokenizer:
        def __call__(self, texts, truncation, max_length=None, verbose=True):
            result = [list(map(int, text.split())) for text in texts]
            return {"input_ids": [ids[:max_length] for ids in result] if truncation else result}

    keys, lost = token_sequences(ToyTokenizer(), ["1 2 5", "1 2", "1 2 7 8", "3 4"], 2)
    frame = pd.DataFrame({"pair_id": ["a", "a", "b", "b"], "label": [1, 0, 0, 1]})
    assert token_metrics(frame, keys, lost) == {
        "texts": 4,
        "pairs": 2,
        "truncated_texts": 2,
        "truncated_text_share": 0.5,
        "truncated_pairs": 2,
        "truncated_pair_share": 1.0,
        "tokens_lost": 3,
        "real_pair_collisions": 1,
        "opposite_class_collisions": 2,
    }


def test_tfidf_fits_training_only_and_uses_vectorizer_casing():
    frame = pd.DataFrame({"pair_id": ["a", "a", "b", "b"], "label": [1, 0, 1, 0], "language": ["en"] * 4})
    texts = ["Cat", "cat", "unseen", "cat"]
    folded = tfidf_report(frame, texts, 2, (1, 1), "none", True)
    cased = tfidf_report(frame, texts, 2, (1, 1), "none", False)
    assert folded["development"] == {"real_pair_collisions": 1, "opposite_class_collisions": 2}
    assert cased["development"] == {"real_pair_collisions": 0, "opposite_class_collisions": 0}
    assert folded["empty_validation_vectors"] == cased["empty_validation_vectors"] == 1
    stopped = tfidf_report(frame, ["the Cat", "cat", "the", "cat"], 2, (1, 1), "corpus", True)
    assert stopped["empty_validation_vectors"] == 1
    assert stopped["train"]["real_pair_collisions"] == 1


def test_minimum_shared_shingles_filters_short_passages():
    texts = (["one two three four five six"], ["one two three four five other"])
    assert score_links(*texts, passage=True, minimum_shared=1)[0] == {(0, 0)}
    assert score_links(*texts, passage=True, minimum_shared=2)[0] == set()

import json

import numpy as np
import pandas as pd
import pytest

from pair_aware.analysis import describe_behaviour, describe_errors, describe_pairs
from pair_aware.analysis.contrasts import CURVE, PAIRED, neural, primary, secondary
from pair_aware.analysis.errors import (
    agreement_counts,
    band_interval,
    matched_seeds,
    outcome_counts,
    pair_frame,
    sample_cases,
    stratum_rows,
)
from pair_aware.analysis.pair_values import (
    BANDS,
    assign_bands,
    band_limits,
    compare_words,
    edit_distance,
    edit_kinds,
    original_pairs,
    pair_values,
    recurring_edits,
)
from pair_aware.analysis.resampling import build_design, run_metrics
from pair_aware.analysis.table import group_runs
from pair_aware.data.storage import write_examples
from pair_aware.pairing.tables import build_pairs
from pair_aware.results.loader import load_runs
from pair_aware.schema import Example
from tests.test_analysis import SEEDS, examples, scored, store


def reference_distance(left, right):
    table = np.zeros((len(left) + 1, len(right) + 1), dtype=int)
    table[:, 0], table[0] = range(len(left) + 1), range(len(right) + 1)
    for i, a in enumerate(left, start=1):
        for j, b in enumerate(right, start=1):
            table[i, j] = min(table[i - 1, j] + 1, table[i, j - 1] + 1, table[i - 1, j - 1] + (a != b))
    return table[-1, -1]


def test_edit_distance_equals_the_reference():
    generator = np.random.default_rng(0)
    for _ in range(200):
        left, right = (list(generator.choice(list("abcd"), generator.integers(0, 9))) for _ in range(2))
        assert edit_distance(left, right) == reference_distance(left, right)


def test_values_equal_hand_counts():
    values = compare_words("A dog runs fast", "a cat runs")
    assert values == {
        "word_jaccard": 2 / 5,
        "word_edits": 2,
        "edited_share": 2 / 4,
        "length_difference": 1 / 4,
    }
    assert compare_words("!", "?")["word_jaccard"] == 1


def corpus(split, pairs, corpus_name="c", prefix=""):
    generator = np.random.default_rng(pairs)
    rows = []
    for pair in range(pairs):
        shared = " ".join(generator.choice(["one", "two", "three", "four", "five"], generator.integers(2, 9)))
        for label, word in ((1, "good"), (0, "bad")):
            ending = " more words here" * (pair % 3) if label else ""
            text = f"What {pair}? {shared} {word}{ending}"
            rows.append((f"{prefix}{pair}.{'contrast' if label else 'original'}", f"{prefix}{pair}", label, text))
    return [
        Example(key, corpus_name, "en", "", pair, f"{split}{pair}", "topic", text, label, str(label), split)
        for key, pair, label, text in rows
    ]


def table_of(rows):
    return pd.DataFrame([vars(row) for row in rows])


def fake_vectors(texts, store=None):
    return np.stack([np.random.default_rng(len(text)).normal(size=8) for text in texts])


def test_bands_use_only_the_limits_of_training():
    training, test = table_of(corpus("train", 40)), table_of(corpus("test", 25))
    known = pair_values(training, original_pairs(training), fake_vectors(training["text"]))
    limits = band_limits(known)
    values = pair_values(test, original_pairs(test), fake_vectors(test["text"]))
    bands = assign_bands(values, limits)
    assert set(np.unique(bands)) <= set(BANDS)
    lowest = values["cosine"] <= limits["cosine"][0]
    assert ((bands["cosine"] == "lowest") == lowest).all()
    assert assign_bands(values.head(3), limits).equals(bands.head(3))


def test_recurring_edits_are_learned_from_training_pairs():
    training = table_of(corpus("train", 40))
    marked = recurring_edits(training)
    assert "good" in marked.positive
    assert "bad" in marked.negative
    test = table_of(corpus("test", 3))
    swapped = test.assign(label=1 - test["label"])
    assert set(edit_kinds(test, marked)) == {"usual side"}
    assert set(edit_kinds(swapped, marked)) == {"opposite side"}


def test_counts_add_up_to_the_test_set():
    frame, _ = examples(60)
    first, second = (pair_frame(scored(frame, 0.4, seed, rounded=True)) for seed in (1, 2))
    counts = outcome_counts(first)
    assert sum(counts.values()) == 2 * counts["pairs"] == 120
    agreement = agreement_counts(first["exact"], second["exact"])
    assert sum(agreement.values()) == 60
    assert agreement["both"] + agreement["only_first"] == counts["exact"]


def test_single_run_of_a_deterministic_model_meets_every_seed():
    one, many = {42: {"text": "a"}}, {13: {"text": "b"}, 21: {"text": "c"}}
    assert matched_seeds(one, many) == [(13, one[42], many[13]), (21, one[42], many[21])]
    assert matched_seeds(many, one) == [(13, many[13], one[42]), (21, many[21], one[42])]
    with pytest.raises(ValueError, match="different seeds"):
        matched_seeds(many, {13: {}, 42: {}})


def test_strata_partition_the_overall_metrics(tmp_path):
    frame, groups = examples()
    condition = neural("real", "ce")
    store(tmp_path, "c", condition, frame, 0.7, SEEDS)
    runs = group_runs(load_runs(tmp_path, "c")[0])
    design = build_design(groups, 50, 0)
    codes = pd.Series(design.groups, index=design.example_ids)
    pair_groups = pd.Series({str(pair): codes[f"{pair}.a"] for pair in range(30)})
    bands = pd.DataFrame({"x": np.where(np.arange(30) < 14, "low", "high"), "all": "one"}, index=pair_groups.index)
    table = pd.DataFrame(stratum_rows(runs, bands, pair_groups, design, "c"))
    whole = [run_metrics(run.predictions, design, None) for run in runs[condition]]
    for metric in ("accuracy", "pairwise_accuracy", "pair_exact_match"):
        expected = np.mean([item[metric][0] for item in whole])
        rows = table[table["metric"] == metric]
        assert rows.query("measure == 'all'")["mean"].item() == pytest.approx(expected)
        parts = rows.query("measure == 'x'")
        assert (parts["mean"] * parts["pairs"]).sum() / 30 == pytest.approx(expected)
        assert parts["pairs"].sum() == 30
        assert (parts["low_95"] <= parts["mean"]).all()


def test_small_strata_have_no_interval():
    values = np.random.default_rng(0).random((5, 21))
    assert np.isnan(band_interval(values, 9)).all()
    assert not np.isnan(band_interval(values, 10)).any()


def test_cases_are_reproducible_and_balanced():
    index = pd.Index([str(number) for number in range(80)])
    first, second = (pd.Series(np.arange(80) // size % 2 == 0, index=index) for size in (1, 2))
    bands = pd.Series(np.where(np.arange(80) < 40, "low", "high"), index=index)
    chosen = sample_cases(first, second, bands, 3, 5)
    assert chosen.equals(sample_cases(first.copy(), second.copy(), bands, 3, 5))
    assert (chosen.groupby(["pattern", "band"]).size() == 3).all()
    assert len(chosen) == 24
    assert set(chosen["available"]) == {10}


def prepared_pairs(seen):
    class Prepared:
        def __init__(self, train, strategy, seed, *_, **__):
            size = len(train) // 2
            seen.extend(train["text"])
            self.tables = [build_pairs(train, strategy, seed, np.random.default_rng(0).random((size, size)))]

    return Prepared


@pytest.mark.parametrize(("name", "lowercase"), [("paradetox", True), ("imdb_cad", False)])
def test_pairs_are_read_with_the_text_given_to_the_models(tmp_path, monkeypatch, name, lowercase):
    seen: list[str] = []
    monkeypatch.setattr(describe_pairs, "resolve_pairs", prepared_pairs(seen))
    monkeypatch.setattr(describe_pairs, "embed_texts", lambda texts, _: seen.extend(texts) or fake_vectors(texts))
    for split, folder in (("train", "development"), ("validation", "development"), ("test", "evaluation")):
        write_examples(corpus(split, 12, name, split), tmp_path / folder / name / f"{split}.jsonl")
    options = [f"--{folder}={tmp_path / folder}" for folder in ("development", "evaluation")]
    describe_pairs.main(["--dataset", name, *options, "--output", str(tmp_path / "out")])
    assert seen
    assert all(text == text.lower() for text in seen) == lowercase


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.setattr(describe_pairs, "DATASETS", {"imdb_cad": "imdb_cad", "imdb_contrast": "imdb_cad"})
    monkeypatch.setattr(describe_errors, "DATASETS", ("imdb_cad", "imdb_contrast"))
    monkeypatch.setattr(describe_pairs, "embed_texts", fake_vectors)

    monkeypatch.setattr(describe_pairs, "resolve_pairs", prepared_pairs([]))
    development, evaluation = tmp_path / "development", tmp_path / "evaluation"
    write_examples(corpus("train", 40, "imdb_cad", "t"), development / "imdb_cad" / "train.jsonl")
    write_examples(corpus("validation", 5, "imdb_cad", "v"), development / "imdb_cad" / "validation.jsonl")
    for name in ("imdb_cad", "imdb_contrast"):
        write_examples(corpus("test", 20, name), evaluation / name / "test.jsonl")
    settings = {"corpus": "imdb_cad", "model": "linear_svm", "values": {"ngram_range": [1, 1], "stop_words": "none"}}
    (tmp_path / "traditional.json").write_text(json.dumps({"settings": [settings]}))
    output = tmp_path / "analysis"
    describe_pairs.main(
        ["--development", str(development), "--evaluation", str(evaluation), "--output", str(output)]
        + ["--traditional", str(tmp_path / "traditional.json")]
    )
    return tmp_path, output, evaluation


def test_descriptions_have_no_text_and_can_be_repeated_without_the_corpora(published):
    root, output, evaluation = published
    pairs = describe_errors.read_pairs(output / "pairs" / "imdb_contrast.csv")
    assert len(pairs) == 20
    assert (pairs["reference_group"] == pairs["group_id"]).all()
    assert set(pairs["shared_opening"]) == {"yes"}
    frame = pd.DataFrame(
        [(row.example_id, row.pair_id, row.label) for row in corpus("test", 20)],
        columns=["example_id", "pair_id", "label"],
    )
    needed = set().union(*(item.conditions for item in (*primary(), *secondary())))
    for name in ("imdb_cad", "imdb_contrast"):
        for condition in needed:
            if condition.fraction != CURVE:
                store(root / "runs", name, condition, frame, 1.0, SEEDS[:2])
    options = ["--root", str(root / "runs"), "--output", str(output), "--draws", "20", "--workers", "1"]
    describe_errors.main([*options, "--evaluation", str(evaluation)])
    files = {path: path.read_bytes() for path in output.rglob("*.csv")}
    describe_errors.main([*options, "--evaluation", str(root / "absent")])
    assert files == {path: path.read_bytes() for path in output.rglob("*.csv")}
    assert not any(b"What" in content or b"good" in content for content in files.values())
    change = pd.read_csv(output / "change.csv")
    assert set(change["metric"]) == set(describe_errors.CHANGE_METRICS)
    agreement = pd.read_csv(output / "agreement.csv")
    total = agreement[["both", "only_first", "only_second", "neither"]].sum(axis=1)
    assert set(total[agreement["unit"] == "text"]) == {40}
    assert set(total[agreement["unit"] != "text"]) == {20}


def test_portuguese_study_is_described_apart_from_the_official_one(tmp_path, monkeypatch):
    monkeypatch.setattr(describe_pairs, "embed_texts", fake_vectors)
    monkeypatch.setattr(describe_pairs, "resolve_pairs", prepared_pairs([]))
    monkeypatch.setattr(describe_behaviour, "PORTUGUESE_DATASETS", ("porsimplessent", "museum_pt"))
    development, evaluation, supplementary = (tmp_path / name for name in ("dev", "eval", "supplementary"))
    name = "porsimplessent"
    for split, pairs in (("train", 40), ("validation", 5)):
        write_examples(corpus(split, pairs, name, split), development / name / f"{split}.jsonl")
    for dataset in (name, "museum_pt"):
        write_examples(corpus("test", 20, dataset), evaluation / dataset / "test.jsonl")
    settings = {"corpus": name, "model": "linear_svm", "values": {"ngram_range": [1, 1], "stop_words": "none"}}
    (tmp_path / "traditional.json").write_text(json.dumps({"settings": [settings]}))
    output = supplementary / "analysis" / "portuguese"
    options = ["--dataset", name, "--dataset", "museum_pt", "--output", str(output)]
    options += ["--development", str(development), "--evaluation", str(evaluation)]
    describe_pairs.main([*options, "--traditional", str(tmp_path / "traditional.json")])
    frame = table_of(corpus("test", 20))[["example_id", "pair_id", "label"]]
    both = ("individual", "balanced", *PAIRED)
    conditions = {neural(strategy, loss) for loss in ("ce", "contrastive") for strategy in both}
    conditions |= {neural(strategy, "margin") for strategy in PAIRED} | {neural("dissimilarity", "ce")}
    for dataset in (name, "museum_pt"):
        for condition in conditions:
            store(supplementary / "p1_portuguese_pairs" / "runs", dataset, condition, frame, 1.0, SEEDS[:3])
    options = ["--study", "p1_portuguese_pairs", "--supplementary", str(supplementary), "--draws", "20"]
    describe_behaviour.main([*options, "--evaluation", str(evaluation), "--workers", "1"])
    assert not (supplementary / "analysis" / "behaviour").exists()
    consistency = pd.read_csv(output / "behaviour" / "consistency.csv")
    assert set(consistency["dataset"]) == {name, "museum_pt"}
    assert not consistency["contrast"].str.contains("logistic").any()
    assert set(pd.read_csv(output / "behaviour" / "partners.csv")["dataset"]) == {name}

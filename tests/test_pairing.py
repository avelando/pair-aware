import hashlib
import itertools
import json
import multiprocessing
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pair_aware.pairing import (
    PairsNotPreparedError,
    build_epoch_pairs,
    build_pairs,
    describe_pairs,
    embeddings,
    ensure_embeddings,
    resolve_pairs,
    select_fraction,
    split_by_label,
)
from pair_aware.pairing.tables import word_overlap


def make_frame(group_sizes, split="train"):
    rows = []
    pair = 0
    for group, size in enumerate(group_sizes):
        for _ in range(size):
            for label, suffix in ((1, "p"), (0, "n")):
                rows.append(
                    {
                        "example_id": f"e{pair:03d}{suffix}",
                        "pair_id": f"pair{pair:03d}",
                        "group_id": f"g{group:03d}",
                        "text": f"text {pair} {suffix}",
                        "label": label,
                        "split": split,
                    }
                )
            pair += 1
    return pd.DataFrame(rows)


def assert_one_to_one(frame, pairs):
    positives = set(frame.loc[frame["label"] == 1, "example_id"])
    negatives = set(frame.loc[frame["label"] == 0, "example_id"])
    assert sorted(pairs["positive_id"]) == sorted(positives)
    assert sorted(pairs["negative_id"]) == sorted(negatives)


def assert_no_shared_group(frame, pairs):
    groups = frame.set_index("example_id")["group_id"]
    assert (groups.loc[pairs["positive_id"]].to_numpy() != groups.loc[pairs["negative_id"]].to_numpy()).all()


def random_similarity(size, seed=0):
    return np.random.default_rng(seed).random((size, size)).astype(np.float32)


def test_real_pairs_follow_pair_id():
    frame = make_frame([1, 2, 1])
    pairs = build_pairs(frame.sample(frac=1, random_state=3), "real", 0)
    assert_one_to_one(frame, pairs)
    ids = frame.set_index("example_id")["pair_id"]
    assert list(ids.loc[pairs["positive_id"]]) == list(ids.loc[pairs["negative_id"]])


@pytest.mark.parametrize("sizes", [[1, 1], [2, 2], [3, 1, 1, 1], [1] * 12, [5, 3, 2]])
def test_random_pairs_respect_constraints(sizes):
    frame = make_frame(sizes)
    for seed in range(20):
        pairs = build_pairs(frame, "random", seed)
        assert_one_to_one(frame, pairs)
        assert_no_shared_group(frame, pairs)


def test_random_pairs_are_seeded_and_row_order_independent():
    frame = make_frame([1] * 30)
    first = build_pairs(frame, "random", 13)
    again = build_pairs(frame.sample(frac=1, random_state=1), "random", 13)
    other = build_pairs(frame, "random", 21)
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)


@pytest.mark.parametrize("strategy", ["random", "similarity", "dissimilarity"])
def test_impossible_group_structure_raises(strategy):
    with pytest.raises(ValueError, match="more than half"):
        build_pairs(make_frame([3, 1]), strategy, 0, random_similarity(4))


@pytest.mark.parametrize("strategy, optimum", [("similarity", max), ("dissimilarity", min)])
def test_assignment_optimizes_allowed_total(strategy, optimum):
    frame = make_frame([2, 1, 1, 1, 1])
    similarity = random_similarity(6, 5)
    pairs = build_pairs(frame, strategy, 0, similarity)
    assert_one_to_one(frame, pairs)
    assert_no_shared_group(frame, pairs)
    positives, negatives = split_by_label(frame)
    allowed = positives["group_id"].to_numpy()[:, None] != negatives["group_id"].to_numpy()
    best = optimum(
        similarity[range(6), order].sum()
        for order in itertools.permutations(range(6))
        if allowed[range(6), order].all()
    )
    columns = pd.Index(negatives["example_id"]).get_indexer(pairs["negative_id"])
    assert similarity[range(6), columns].sum() == pytest.approx(float(best), abs=1e-5)


def test_similarity_preserves_float64_ordering():
    frame = make_frame([1, 1, 1])
    similarity = np.ones((3, 3))
    similarity[range(3), [2, 0, 1]] += 1e-10
    pairs = build_pairs(frame, "similarity", 0, similarity)
    assert pairs["negative_id"].tolist() == ["e002n", "e000n", "e001n"]


def test_word_overlap_equals_the_jaccard_index_of_each_pair():
    left, right = [["a", "b"], ["c"], []], [["b", "a", "a"], ["b", "d"], ["e"]]
    expected = [[1, 1 / 3, 0], [0, 0, 0], [0, 0, 0]]
    assert np.allclose(word_overlap(left, right), expected)


def test_matched_partners_are_as_close_as_the_originals_without_being_them():
    frame = make_frame([1] * 6).assign(text="um dois três")
    similarity = np.full((6, 6), 0.2)
    similarity[range(6), range(6)] = 0.9
    near = [1, 0, 3, 2, 5, 4]
    similarity[range(6), near] = 0.88
    similarity[range(6), [2, 3, 4, 5, 0, 1]] = 0.99
    pairs = build_pairs(frame, "matched", 0, similarity)
    assert_one_to_one(frame, pairs)
    assert_no_shared_group(frame, pairs)
    assert pairs["negative_id"].tolist() == [f"e{index:03d}n" for index in near]
    closest = build_pairs(frame, "similarity", 0, similarity)
    assert closest["negative_id"].tolist() != pairs["negative_id"].tolist()


def test_diagnostics_hand_computed():
    frame = make_frame([1, 1]).assign(text=["abc", "xyz", "abc", "abc def"])
    pairs = build_pairs(frame, "random", 0)
    vectors = np.array([[2, 0], [0, 7], [5, 0], [3, 0]])
    result = describe_pairs(frame, pairs, vectors)
    assert result["cosine_similarity"] == {
        "mean": 0.5,
        "sd": 0.5,
        "min": 0,
        "p25": 0.25,
        "median": 0.5,
        "p75": 0.75,
        "max": 1,
    }
    assert result["word_jaccard"] == pytest.approx(0.25)
    assert result["char_ngram_similarity"] == pytest.approx(0.1)
    assert result["absolute_length_difference"] == pytest.approx(2)
    assert result["relative_length_difference"] == pytest.approx(2 / 7)
    assert result["nearest_negative_share"] == pytest.approx(0.5)
    assert result["real_pair_overlap"] == 0
    assert describe_pairs(frame.iloc[::-1], pairs, vectors[::-1]) == result
    assert describe_pairs(frame, build_pairs(frame, "real", 0), vectors)["real_pair_overlap"] == 1


def test_similarity_requires_matrix_of_right_shape():
    frame = make_frame([1, 1])
    with pytest.raises(ValueError):
        build_pairs(frame, "similarity", 0)
    with pytest.raises(ValueError):
        build_pairs(frame, "similarity", 0, random_similarity(3))


def test_broken_pair_table_is_rejected():
    with pytest.raises(ValueError):
        build_pairs(make_frame([1, 1]).iloc[1:], "real", 0)


def test_fractions_are_nested_whole_groups_and_order_independent():
    frame = make_frame([1, 2, 3, 1, 1, 2] * 5)
    previous = set()
    for fraction in (0.1, 0.25, 0.5, 1.0):
        subset = select_fraction(frame, fraction, 42)
        shuffled = select_fraction(frame.sample(frac=1, random_state=2), fraction, 42)
        ids = set(subset["example_id"])
        assert ids == set(shuffled["example_id"])
        assert previous <= ids
        assert len(subset) >= fraction * len(frame) - 1
        assert len(subset) <= fraction * len(frame) + 6
        groups = set(subset["group_id"])
        assert len(subset) == frame["group_id"].isin(groups).sum()
        previous = ids
    assert previous == set(frame["example_id"])
    assert set(select_fraction(frame, 0.25, 13)["example_id"]) != set(select_fraction(frame, 0.25, 42)["example_id"])


def identity_vectors(texts):
    return np.eye(len(texts), dtype=np.float32)


def test_dynamic_pairs_are_seeded_per_epoch():
    frame = make_frame([1] * 20)
    first = build_epoch_pairs(frame, 19, 4)
    again = build_epoch_pairs(frame.iloc[::-1], 19, 5)
    other = build_epoch_pairs(frame, 20, 4)
    for current, repeated, different in zip(first, again[:4], other, strict=True):
        pd.testing.assert_frame_equal(current, repeated)
        assert not current.equals(different)
        assert_one_to_one(frame, current)
        assert_no_shared_group(frame, current)
    assert len({tuple(table["negative_id"]) for table in first}) == 4


@pytest.mark.parametrize("strategy", ["random", "random_dynamic", "similarity", "dissimilarity", "real"])
def test_store_reuses_verified_tables_and_rebuilds_damage(tmp_path, strategy):
    frame = make_frame([2, 1, 1])
    calls = []

    def embed(texts):
        calls.append(texts)
        return identity_vectors(texts)

    artifact = resolve_pairs(frame, strategy, 3, 2, tmp_path, embed)
    retrieved = resolve_pairs(frame.iloc[::-1], strategy, 3, 2, tmp_path, embed)
    assert artifact.record == retrieved.record
    assert artifact.sha256 == retrieved.sha256 == artifact.record["sha256"]
    assert len(calls) == 1
    assert len(artifact.tables) == (2 if strategy == "random_dynamic" else 1)
    assert len(artifact.tables) == len(artifact.record["diagnostics"])
    for table, reloaded, diagnostics in zip(
        artifact.tables, retrieved.tables, artifact.record["diagnostics"], strict=True
    ):
        pd.testing.assert_frame_equal(table, reloaded)
        assert_one_to_one(frame, table)
        if strategy != "real":
            assert_no_shared_group(frame, table)
        assert diagnostics["real_pair_overlap"] == int(strategy == "real")
        assert set(diagnostics["cosine_similarity"]) == {
            "mean",
            "sd",
            "min",
            "p25",
            "median",
            "p75",
            "max",
        }

    folder = tmp_path / artifact.key
    (folder / "pairs.csv").write_text("positive_id,negative_id\nwrong,table\n")
    rebuilt = resolve_pairs(frame, strategy, 3, 2, tmp_path, embed)
    assert rebuilt.record == artifact.record
    changed = json.loads((folder / "record.json").read_text())
    changed["diagnostics"] = []
    (folder / "record.json").write_text(json.dumps(changed))
    assert resolve_pairs(frame, strategy, 3, 2, tmp_path, embed).record == artifact.record
    assert len(calls) == 3
    assert not list(tmp_path.rglob("*.npy"))
    assert not list(tmp_path.rglob("*.sqlite"))


@pytest.mark.parametrize("column", ["example_id", "label", "pair_id", "group_id", "text"])
def test_key_covers_training_row_content(tmp_path, column):
    frame = make_frame([1, 1, 1])
    original = resolve_pairs(frame, "random", 3, 2, tmp_path, identity_vectors)
    modified = frame.copy()
    if column == "label":
        modified.loc[:1, column] = 1 - modified.loc[:1, column]
    else:
        modified.loc[:1, column] += "-changed"
    assert resolve_pairs(modified, "random", 3, 2, tmp_path, identity_vectors).key != original.key


@pytest.mark.parametrize(
    "field",
    [
        "DEFAULT_ENCODER",
        "DEFAULT_ENCODER_REVISION",
        "ENCODER_PREFIX",
        "ENCODER_MAX_LENGTH",
        "ENCODER_POOLING",
        "ENCODER_NORMALIZATION",
    ],
)
def test_key_covers_encoder_settings(tmp_path, monkeypatch, field):
    frame = make_frame([1, 1, 1])
    original = resolve_pairs(frame, "random", 3, 2, tmp_path, identity_vectors)
    value = getattr(embeddings, field)
    monkeypatch.setattr(embeddings, field, value + 1 if isinstance(value, int) else value + "-changed")
    modified = resolve_pairs(frame, "random", 3, 2, tmp_path, identity_vectors)
    assert modified.key != original.key


def test_cache_key_covers_strategy_source_and_used_parameters(tmp_path, monkeypatch):
    frame = make_frame([1, 1, 1])

    def key(strategy, seed=3, epochs=2):
        return resolve_pairs(frame, strategy, seed, epochs, tmp_path, identity_vectors).key

    strategies = ("random", "random_dynamic", "similarity", "dissimilarity", "real")
    keys = {strategy: key(strategy) for strategy in strategies}
    assert len(set(keys.values())) == len(strategies)
    for strategy in strategies:
        assert (key(strategy, seed=5) != keys[strategy]) == strategy.startswith("random")
        assert (key(strategy, epochs=4) != keys[strategy]) == (strategy == "random_dynamic")
    read_bytes = Path.read_bytes

    def updated_source(path):
        content = read_bytes(path)
        return content + b"\n" if path.name == "tables.py" else content

    monkeypatch.setattr(Path, "read_bytes", updated_source)
    assert key("random") != keys["random"]


def test_resolve_uses_only_selected_training_rows(tmp_path):
    frame = make_frame([5, 1, 1, 1, 1, 1])
    subset = select_fraction(frame, 0.01, 3)
    assert len(subset) < len(frame)
    expected = set(subset["text"])
    calls = []

    def embed(texts):
        calls.append(set(texts))
        return identity_vectors(texts)

    for strategy in ("random", "random_dynamic", "similarity", "dissimilarity", "real"):
        artifact = resolve_pairs(subset, strategy, 3, 2, tmp_path, embed)
        for table in artifact.tables:
            assert_one_to_one(subset, table)
    assert calls == [expected] * 5
    with pytest.raises(ValueError, match="train"):
        resolve_pairs(subset.assign(split="validation"), "real", 3, 2, tmp_path, embed)
    with pytest.raises(ValueError, match="train"):
        resolve_pairs(subset.drop(columns="split"), "real", 3, 2, tmp_path, embed)
    assert calls == [expected] * 5


def _resolve_in_process(folder, barrier):
    def embed(texts):
        with (Path(folder) / "calls").open("a") as stream:
            stream.write("embed\n")
        return identity_vectors(texts)

    barrier.wait(timeout=10)
    resolve_pairs(make_frame([1] * 10), "similarity", 0, 1, folder, embed)


def test_concurrent_processes_build_one_artifact(tmp_path):
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(2)
    processes = [context.Process(target=_resolve_in_process, args=(tmp_path, barrier)) for _ in range(2)]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=15)
        assert [process.exitcode for process in processes] == [0, 0]
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
    assert (tmp_path / "calls").read_text().splitlines() == ["embed"]
    assert len(list(tmp_path.glob("*/pairs.csv"))) == 1


def _text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stable_vectors(texts):
    return np.array([list(bytes.fromhex(_text_sha256(text))[:8]) for text in texts], dtype="<f4")


def test_prepared_embeddings_cover_all_subsets_without_loading_model(tmp_path, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return _stable_vectors(texts)

    monkeypatch.setattr(embeddings, "_encode", encode)
    frame = make_frame([2, 2, 1, 1, 1, 1])
    texts = frame["text"].tolist()
    assert ensure_embeddings([*reversed(texts), texts[0]], tmp_path) == len(texts)
    assert calls == [sorted(texts, key=_text_sha256)]

    def unexpected_encode(texts):
        pytest.fail("Prepared texts must not be encoded again")

    monkeypatch.setattr(embeddings, "_encode", unexpected_encode)
    assert ensure_embeddings(texts, tmp_path) == 0
    for fraction, strategy in [(1.0, "random"), (0.75, "similarity"), (0.5, "dissimilarity"), (0.5, "real")]:
        subset = select_fraction(frame, fraction, 11)
        artifact = resolve_pairs(subset, strategy, 3, 2, tmp_path)
        assert_one_to_one(subset, artifact.tables[0])
        positives, negatives = split_by_label(subset)
        ordered = positives["text"].tolist() + negatives["text"].tolist()
        assert artifact.record["embeddings_sha256"] == hashlib.sha256(_stable_vectors(ordered).tobytes()).hexdigest()
    assert len(list(tmp_path.glob("embeddings/*/*.sqlite"))) == 1


def test_cache_encodes_only_missing_unique_texts(tmp_path, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return _stable_vectors(texts)

    monkeypatch.setattr(embeddings, "_encode", encode)
    frame = make_frame([1, 1])
    texts = frame["text"].tolist()
    assert ensure_embeddings(texts[:2], tmp_path) == 2
    assert ensure_embeddings(texts[1:] + [texts[-1]], tmp_path) == 2
    assert calls == [sorted(texts[:2], key=_text_sha256), sorted(texts[2:], key=_text_sha256)]
    resolve_pairs(frame, "random", 0, 1, tmp_path)
    assert len(calls) == 2
    assert len(list(tmp_path.glob("embeddings/*/*.sqlite"))) == 2


def test_cache_repairs_only_the_embedding_with_a_bad_checksum(tmp_path, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return _stable_vectors(texts)

    monkeypatch.setattr(embeddings, "_encode", encode)
    frame = make_frame([1, 1, 1])
    texts = frame["text"].tolist()
    assert ensure_embeddings(texts, tmp_path) == len(texts)
    (shard,) = tmp_path.glob("embeddings/*/*.sqlite")
    with closing(sqlite3.connect(shard)) as database, database:
        database.execute(
            "UPDATE embeddings SET vector = ? WHERE text_sha256 = ?",
            (np.zeros(8, dtype="<f4").tobytes(), _text_sha256(texts[0])),
        )
    artifact = resolve_pairs(frame, "random", 3, 1, tmp_path)
    verified = resolve_pairs(frame, "real", 3, 1, tmp_path)
    assert calls[1:] == [[texts[0]]]
    assert artifact.record["embeddings_sha256"] == verified.record["embeddings_sha256"]


def test_required_tables_are_never_built_or_repaired(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", _stable_vectors)
    frame = make_frame([1, 1, 1])
    ensure_embeddings(frame["text"].tolist(), tmp_path)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(PairsNotPreparedError):
        resolve_pairs(frame, "random", 3, 1, tmp_path, require_prepared=True)
    assert sorted(tmp_path.rglob("*")) == before
    built = resolve_pairs(frame, "random", 3, 1, tmp_path)
    loaded = resolve_pairs(frame, "random", 3, 1, tmp_path, require_prepared=True)
    assert loaded.sha256 == built.sha256 and loaded.record == built.record
    with pytest.raises(PairsNotPreparedError):
        resolve_pairs(frame, "random", 4, 1, tmp_path, require_prepared=True)
    table = tmp_path / built.key / "pairs.csv"
    table.write_text(table.read_text() + "x,y\n")
    damaged = table.read_bytes()
    with pytest.raises(PairsNotPreparedError):
        resolve_pairs(frame, "random", 3, 1, tmp_path, require_prepared=True)
    assert table.read_bytes() == damaged


def test_embedding_namespace_covers_only_encoder_source_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", _stable_vectors)
    assert ensure_embeddings(["synthetic"], tmp_path) == 1
    read_bytes = Path.read_bytes

    def changed_diagnostics(path):
        return read_bytes(path) + (b"\n" if path.name == "diagnostics.py" else b"")

    def changed_embeddings(path):
        return read_bytes(path) + (b"\n" if path.name == "embeddings.py" else b"")

    monkeypatch.setattr(Path, "read_bytes", changed_diagnostics)
    assert ensure_embeddings(["synthetic"], tmp_path) == 0
    monkeypatch.setattr(Path, "read_bytes", changed_embeddings)
    assert ensure_embeddings(["synthetic"], tmp_path) == 1
    monkeypatch.setattr(embeddings, "ENCODER_PREFIX", "new prefix")
    assert ensure_embeddings(["synthetic"], tmp_path) == 1
    assert len(list(tmp_path.glob("embeddings/*/*.sqlite"))) == 3


def _prepare_in_process(folder, barrier, texts):
    def encode(missing):
        with (folder / "encoded").open("a") as stream:
            stream.write("\n".join(missing) + "\n")
        return _stable_vectors(missing)

    embeddings._encode = encode
    barrier.wait(timeout=10)
    ensure_embeddings(texts, folder)


def test_concurrent_embedding_preparation_encodes_overlapping_text_only_once(tmp_path):
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(2)
    requests = [["overlap", "first"], ["second", "overlap"]]
    processes = [context.Process(target=_prepare_in_process, args=(tmp_path, barrier, texts)) for texts in requests]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=15)
        assert [process.exitcode for process in processes] == [0, 0]
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
    assert sorted((tmp_path / "encoded").read_text().splitlines()) == ["first", "overlap", "second"]
    assert ensure_embeddings(["first", "overlap", "second"], tmp_path) == 0


def test_fraction_and_dynamic_pairing_use_distinct_seed_streams(monkeypatch):
    seeds = []
    default_rng = np.random.default_rng

    def track_seed(seed):
        seeds.append(tuple(seed))
        return default_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", track_seed)
    frame = make_frame([1] * 20)
    select_fraction(frame, 0.5, 42)
    build_epoch_pairs(frame, 42, 3)
    fraction, *dynamic = seeds
    assert fraction[0] == 42
    assert len(dynamic) == 3
    assert all(seed == 42 and stream != fraction[1] and epoch == i for i, (seed, stream, epoch) in enumerate(dynamic))
    assert len({stream for _, stream, _ in dynamic}) == 1


@pytest.mark.parametrize("strategy", ["random", "random_dynamic", "similarity", "dissimilarity", "real"])
def test_nearest_share_matches_full_cosine_matrix(tmp_path, strategy):
    size = 300
    frame = make_frame([1] * size)
    vectors = np.random.default_rng(42).normal(size=(size * 2, 12))
    artifact = resolve_pairs(frame, strategy, 3, 2, tmp_path, lambda texts: vectors)
    positives, negatives = split_by_label(frame)
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarities = normalized[:size] @ normalized[size:].T
    for table, diagnostic in zip(artifact.tables, artifact.record["diagnostics"], strict=True):
        rows = pd.Index(positives["example_id"]).get_indexer(table["positive_id"])
        columns = pd.Index(negatives["example_id"]).get_indexer(table["negative_id"])
        matches = np.isclose(similarities[rows, columns], similarities[rows].max(axis=1), rtol=0, atol=1e-6)
        assert diagnostic["nearest_negative_share"] == pytest.approx(matches.mean())

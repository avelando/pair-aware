import itertools

import numpy as np
import pandas as pd
import pytest

from pair_aware.pairing import embeddings
from pair_aware.pairing import (
    build_pairs,
    compute_similarity,
    select_fraction,
    similarity_diagnostics,
    split_by_label,
)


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
    assert (
        groups.loc[pairs["positive_id"]].to_numpy()
        != groups.loc[pairs["negative_id"]].to_numpy()
    ).all()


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


@pytest.mark.parametrize("strategy", ["random", "similarity"])
def test_impossible_group_structure_raises(strategy):
    with pytest.raises(ValueError, match="more than half"):
        build_pairs(make_frame([3, 1]), strategy, 0, random_similarity(4))


def test_similarity_maximizes_allowed_total():
    frame = make_frame([2, 1, 1, 1, 1])
    similarity = random_similarity(6, 5)
    pairs = build_pairs(frame, "similarity", 0, similarity)
    assert_one_to_one(frame, pairs)
    assert_no_shared_group(frame, pairs)
    positives, negatives = split_by_label(frame)
    allowed = positives["group_id"].to_numpy()[:, None] != negatives[
        "group_id"
    ].to_numpy()
    best = max(
        similarity[range(6), order].sum()
        for order in itertools.permutations(range(6))
        if allowed[range(6), order].all()
    )
    chosen = pairs.attrs["diagnostics"]["mean_similarity_chosen"] * 6
    assert chosen == pytest.approx(float(best), abs=1e-5)


def test_similarity_diagnostics_hand_computed():
    frame = make_frame([1, 1])
    similarity = np.array([[0.9, 0.2], [0.8, 0.4]], dtype=np.float32)
    pairs = build_pairs(frame, "similarity", 0, similarity)
    result = similarity_diagnostics(frame, pairs, similarity)
    assert result["mean_similarity_chosen"] == pytest.approx(0.5)
    assert result["mean_similarity_real"] == pytest.approx(0.65)
    assert result["nearest_is_real_share"] == pytest.approx(0.5)


def test_similarity_requires_matrix_of_right_shape():
    frame = make_frame([1, 1])
    with pytest.raises(ValueError):
        build_pairs(frame, "similarity", 0)
    with pytest.raises(ValueError):
        build_pairs(frame, "similarity", 0, random_similarity(3))


def test_broken_pair_table_is_rejected():
    with pytest.raises(ValueError):
        build_pairs(make_frame([1, 1]).iloc[1:], "real", 0)


def test_compute_similarity_uses_train_only_and_caches(tmp_path, monkeypatch):
    calls = []

    def encode(texts, name, revision):
        calls.append(texts)
        return np.eye(len(texts), 8, dtype=np.float32)

    monkeypatch.setattr(embeddings, "_encode", encode)
    frame = make_frame([1, 1])
    first = compute_similarity(frame, cache_dir=tmp_path)
    second = compute_similarity(frame, cache_dir=tmp_path)
    assert first.dtype == np.float32
    assert first.shape == (2, 2)
    np.testing.assert_array_equal(first, second)
    assert len(calls) == 1
    override = compute_similarity(frame, cache_dir=tmp_path, embed=lambda texts: np.ones((len(texts), 2)))
    np.testing.assert_array_equal(override, np.full((2, 2), 2, dtype=np.float32))
    mixed = frame.assign(split=["train", "train", "validation", "validation"])
    with pytest.raises(ValueError, match="train"):
        compute_similarity(mixed, cache_dir=tmp_path)


def test_fractions_are_nested_whole_groups_and_order_independent():
    frame = make_frame([1, 2, 3, 1, 1, 2] * 5)
    previous = set()
    for fraction in (0.1, 0.25, 0.5, 1.0):
        subset = select_fraction(frame, fraction, 42)
        shuffled = select_fraction(
            frame.sample(frac=1, random_state=2), fraction, 42
        )
        ids = set(subset["example_id"])
        assert ids == set(shuffled["example_id"])
        assert previous <= ids
        assert len(subset) >= fraction * len(frame) - 1
        assert len(subset) <= fraction * len(frame) + 6
        groups = set(subset["group_id"])
        assert len(subset) == frame["group_id"].isin(groups).sum()
        previous = ids
    assert previous == set(frame["example_id"])
    assert set(select_fraction(frame, 0.25, 13)["example_id"]) != set(
        select_fraction(frame, 0.25, 42)["example_id"]
    )

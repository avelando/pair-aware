import random
from collections import Counter
from dataclasses import replace

import pandas as pd

from pair_aware.data.audit import analyse, failures
from pair_aware.data.clean import clean_pairs
from pair_aware.data.grouping import UnionFind, build_groups, near_duplicates
from pair_aware.data.prepare import assign_groups, drop_near_overlap, to_examples
from pair_aware.data.records import Member, RawPair
from pair_aware.data.split import split_groups
from pair_aware.schema import NEGATIVE, POSITIVE

SPECIFICATION = {"language": "en", "pair_type": "parallel", "label_names": ["yes", "no"]}


def pair(key, positive, negative, split=None):
    return RawPair(
        key,
        split,
        Member(f"{key}.p", positive),
        Member(f"{key}.n", negative),
        POSITIVE,
    )


def distinct_pairs(count):
    generator = random.Random(0)
    words = [
        " ".join("".join(generator.choices("abcdefghij", k=7)) for _ in range(8))
        for _ in range(2 * count)
    ]
    return [pair(str(i), words[2 * i], words[2 * i + 1]) for i in range(count)]


def test_union_find_joins_transitively():
    union = UnionFind(5)
    union.union(0, 1)
    union.union(1, 3)
    assert sorted(map(sorted, union.groups())) == [[0, 1, 3], [2], [4]]


def test_shared_texts_form_one_group():
    keys = [("a", "b"), ("c", "a"), ("d", "c"), ("e", "f")]
    assert sorted(map(sorted, build_groups(keys))) == [[0, 1, 2], [3]]
    assert len(build_groups(keys, [(2, 3)])) == 1


def test_near_duplicates_use_the_threshold():
    base = "the quick brown fox jumps over the lazy dog near the river bank today"
    texts = [base, base + " now", "completely unrelated sentence about tax policy"]
    assert near_duplicates(texts) == [(0, 1)]


def test_split_sizes_and_determinism():
    digests = [f"g{i}" for i in range(100)]
    assignment = split_groups(digests)
    assert Counter(assignment.values()) == {"train": 70, "validation": 10, "test": 20}
    assert split_groups(list(reversed(digests))) == assignment
    assert split_groups(digests, seed=1) != assignment


def test_assignment_does_not_depend_on_row_order():
    pairs = distinct_pairs(30)

    def assignment(items):
        digests, splits, _ = assign_groups(items)
        return {p.key: (d, s) for p, d, s in zip(items, digests, splits)}

    assert assignment(pairs) == assignment(pairs[::-1])


def test_near_duplicate_pairs_stay_together():
    base = "a long enough sentence that differs only in its very last word here"
    pairs = distinct_pairs(20) + [
        pair("x", base + " alpha", "first counterpart qqq"),
        pair("y", base + " alphb", "second counterpart zzz"),
    ]
    digests, splits, summary = assign_groups(pairs)
    assert digests[-1] == digests[-2] and splits[-1] == splits[-2]
    assert summary["near_duplicate_links_merged"] >= 1


def test_invalid_pairs_are_counted_by_reason():
    pairs = [
        pair("1", "", "kept out"),
        pair("2", "Same text!", "same text"),
        pair("3", "shared", "other"),
        pair("4", "another", "Shared."),
        pair("5", "source", "first"),
        pair("6", "source", "second"),
        pair("7", "third", "first"),
        pair("8", "good", "fine"),
    ]
    kept, excluded = clean_pairs(pairs)
    assert [item.key for item in kept] == ["5", "8"]
    assert excluded == {
        "empty_text": 1,
        "identical_members": 1,
        "contradictory_label": 2,
        "extra_counterpart_of_source": 1,
        "repeated_counterpart_text": 1,
    }


def test_leakage_is_removed_from_the_development_side():
    pairs = [
        pair("train-test", "a", "b", "train"),
        pair("train-validation", "c", "d", "train"),
        pair("train-kept", "i", "j", "train"),
        pair("validation-test", "e", "f", "validation"),
        pair("validation-kept", "c", "h", "validation"),
        pair("test-first", "a", "k", "test"),
        pair("test-second", "e", "l", "test"),
    ]
    kept, excluded = clean_pairs(pairs)
    assert [item.key for item in kept] == [
        "train-kept",
        "validation-kept",
        "test-first",
        "test-second",
    ]
    assert excluded == {"train_duplicates_heldout": 2, "validation_duplicates_test": 1}


def test_audit_detects_broken_invariants():
    pairs = distinct_pairs(20)
    digests, splits, _ = assign_groups(pairs)
    examples = to_examples("toy", SPECIFICATION, pairs, digests, splits)
    frame = pd.DataFrame([vars(example) for example in examples])
    assert set(frame["label"]) == {NEGATIVE, POSITIVE}
    report = analyse(frame) | {"processed_checksum_matches_manifest": True}
    assert failures(report) == []
    frame.loc[0, "label"] = NEGATIVE
    frame.loc[2, "split"] = "test" if frame.loc[2, "split"] != "test" else "train"
    report = analyse(frame) | {"processed_checksum_matches_manifest": True}
    found = failures(report)
    assert "pairs.pairs_without_one_positive_and_one_negative" in found
    assert "pairs.pairs_crossing_splits" in found


def test_near_duplicates_are_removed_from_the_development_side():
    base = "the quick brown fox jumps over the lazy dog near the river bank today"
    pairs = distinct_pairs(6)
    authored = [replace(item, split=split) for item, split in zip(pairs, ("train", "validation", "test") * 2)]
    linked = [
        pair("train-near", base, "completely unrelated words here", "train"),
        pair("test-near", f"{base} again", "another separate sentence entirely", "test"),
    ]
    excluded = Counter()
    kept = drop_near_overlap(authored + linked, excluded)
    assert "train-near" not in {item.key for item in kept}
    assert "test-near" in {item.key for item in kept}
    assert excluded["train_near_duplicates_heldout"] >= 1

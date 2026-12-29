from collections import Counter

import pandas as pd

from pair_aware.data.clean import loose_keys
from pair_aware.data.overlap import NEAR_THRESHOLD, PASSAGE_THRESHOLD, RULES, Overlap, compare
from pair_aware.data.records import RawPair
from pair_aware.data.storage import partition_path, read_examples
from pair_aware.data.text import loose_key
from pair_aware.schema import POSITIVE, load_development, require_split


def member_roles(frame: pd.DataFrame, edited_ids: list[str]) -> list[str]:
    edited = set(edited_ids)
    return ["edited" if identifier in edited else "original" for identifier in frame["example_id"]]


def comparison_report(overlap: Overlap, indices: set[int]) -> dict:
    return {
        **{rule: len(affected & indices) for rule, affected in overlap.indices().items()},
        "any_rule": len(set().union(*overlap.indices().values()) & indices),
    }


def development_overlap(texts: list[str], reference: str) -> Overlap:
    train, validation = load_development(reference)
    others = pd.concat([train, validation], ignore_index=True)["text"].map(loose_key).tolist()
    return compare(texts, others)


def exclude_reference_overlap(pairs: list[RawPair], reference: str, excluded: Counter) -> tuple[list[RawPair], dict]:
    texts = [key for pair in pairs for key in loose_keys(pair)]
    overlap = development_overlap(texts, reference)
    matched = {rule: {i // 2 for i in indices} for rule, indices in overlap.indices().items()}
    removed = set().union(*matched.values())
    if removed:
        excluded[f"overlaps_{reference}_development"] = len(removed)
    report = {
        "pairs_by_rule": {rule: len(indices) for rule, indices in matched.items()},
        "excluded_pairs": len(removed),
        "max_similarity": overlap.max_similarity,
        "max_containment": overlap.max_containment,
    }
    return [pair for index, pair in enumerate(pairs) if index not in removed], report


def edited_example_ids(corpus: str, pairs: list[RawPair]) -> list[str]:
    return [f"{corpus}:{(pair.negative if pair.source_label == POSITIVE else pair.positive).key}" for pair in pairs]


def internal_test_overlap(frame: pd.DataFrame, reference: str, edited_ids: list[str]) -> tuple[dict, list[str]]:
    test = read_examples(partition_path(reference, "test"))
    require_split(test, "test")
    overlap = compare(frame["text"].map(loose_key).tolist(), test["text"].map(loose_key).tolist())
    roles = member_roles(frame, edited_ids)
    report = {
        "members_by_role": {
            role: comparison_report(overlap, {i for i, value in enumerate(roles) if value == role})
            for role in ("original", "edited")
        },
        "max_similarity": overlap.max_similarity,
        "max_containment": overlap.max_containment,
        "near_threshold": NEAR_THRESHOLD,
        "shared_passage_threshold": PASSAGE_THRESHOLD,
    }
    matched = set().union(*(overlap.indices()[rule] for rule in RULES))
    return report, [identifier for i, identifier in enumerate(frame["example_id"]) if i in matched]

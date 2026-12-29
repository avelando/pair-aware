import argparse
import json
import sys
from itertools import combinations

import pandas as pd

from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.download import ensure_raw, file_sha256
from pair_aware.data.grouping import NEAR_THRESHOLD, near_duplicates
from pair_aware.data.signals import exclusive_markers, length_summary, surface_signals
from pair_aware.data.text import text_key
from pair_aware.paths import AUDIT_DIR, PROCESSED_DIR, RAW_DIR
from pair_aware.schema import NEGATIVE, POSITIVE, SPLITS, read_examples


def integrity(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "duplicate_example_ids": int(frame["example_id"].duplicated().sum()),
        "empty_texts": int((frame["text"].str.strip() == "").sum()),
        "unknown_splits": int((~frame["split"].isin(SPLITS)).sum()),
        "unknown_labels": int((~frame["label"].isin([NEGATIVE, POSITIVE])).sum()),
    }


def pair_report(frame: pd.DataFrame) -> dict:
    grouped = frame.groupby("pair_id")
    sizes = grouped.size()
    positives = grouped["label"].sum()
    return {
        "pairs": len(sizes),
        "pairs_without_two_members": int((sizes != 2).sum()),
        "pairs_without_one_positive_and_one_negative": int(
            ((sizes != 2) | (positives != 1)).sum()
        ),
        "pairs_crossing_splits": int((grouped["split"].nunique() > 1).sum()),
        "pairs_crossing_groups": int((grouped["group_id"].nunique() > 1).sum()),
        "groups": int(frame["group_id"].nunique()),
        "groups_crossing_splits": int(
            (frame.groupby("group_id")["split"].nunique() > 1).sum()
        ),
    }


def class_distribution(frame: pd.DataFrame) -> dict:
    counts = frame.groupby(["split", "label_name"]).size()
    report: dict = {}
    for (split, name), count in counts.items():
        report.setdefault(split, {})[name] = int(count)
    return report


def duplicate_report(frame: pd.DataFrame) -> dict:
    text_keys = frame["text"].map(text_key)
    grouped = frame.groupby(text_keys)
    return {
        "repeated_normalized_texts": int((grouped.size() > 1).sum()),
        "contradictory_normalized_texts": int((grouped["label"].nunique() > 1).sum()),
        "exact_cross_split_texts": int((grouped["split"].nunique() > 1).sum()),
    }


def near_report(frame: pd.DataFrame) -> dict:
    texts = frame["text"].map(text_key).tolist()
    splits = frame["split"].tolist()
    pairs = frame["pair_id"].tolist()
    labels = frame["label"].tolist()
    crossing = {f"{a}-{b}": 0 for a, b in combinations(SPLITS, 2)}
    within, different_labels, affected = 0, 0, set()
    for left, right in near_duplicates(texts):
        if pairs[left] == pairs[right]:
            continue
        if splits[left] == splits[right]:
            within += 1
            continue
        first, second = sorted((splits[left], splits[right]), key=SPLITS.index)
        crossing[f"{first}-{second}"] += 1
        different_labels += labels[left] != labels[right]
        affected.update(i for i in (left, right) if splits[i] == "test")
    return {
        "threshold": NEAR_THRESHOLD,
        "within_split_text_pairs": within,
        "cross_split_text_pairs": crossing,
        "cross_split_with_different_labels": int(different_labels),
        "test_texts_with_cross_split_neighbour": len(affected),
    }


def member_similarity(frame: pd.DataFrame) -> dict:
    ordered = frame.sort_values(["pair_id", "label"])
    words = [set(text_key(text).split()) for text in ordered["text"]]
    overlap = [
        len(left & right) / len(left | right)
        for left, right in zip(words[::2], words[1::2])
        if left | right
    ]
    series = pd.Series(overlap, dtype=float)
    return {
        "word_jaccard_mean": round(float(series.mean()), 4),
        "word_jaccard_median": round(float(series.median()), 4),
    }


def reference_overlap(frame: pd.DataFrame, reference: pd.DataFrame) -> dict:
    own = frame["text"].map(text_key).tolist()
    other = reference["text"].map(text_key).tolist()
    splits = reference["split"].tolist()
    keys_by_split = {
        split: {key for key, name in zip(other, splits) if name == split}
        for split in SPLITS
    }
    near = {split: set() for split in SPLITS}
    for left, right in near_duplicates(own + other):
        if left < len(own) <= right:
            near[splits[right - len(own)]].add(left)
    report = {}
    for name, label in (("all", None), ("negative", NEGATIVE), ("positive", POSITIVE)):
        chosen = [
            index
            for index, value in enumerate(frame["label"])
            if label is None or value == label
        ]
        report[name] = {
            split: {
                "exact": sum(own[i] in keys_by_split[split] for i in chosen),
                "near": sum(i in near[split] for i in chosen),
            }
            for split in SPLITS
        }
    return report


def failures(report: dict, author_splits: bool) -> list[str]:
    zero = {
        **{f"integrity.{k}": v for k, v in report["integrity"].items() if k != "rows"},
        **{
            f"pairs.{k}": v
            for k, v in report["pairs"].items()
            if k not in ("pairs", "groups")
        },
        "duplicates.contradictory_normalized_texts": report["duplicates"][
            "contradictory_normalized_texts"
        ],
        "duplicates.exact_cross_split_texts": report["duplicates"][
            "exact_cross_split_texts"
        ],
    }
    if not author_splits:
        crossing = report["near_duplicates"]["cross_split_text_pairs"]
        zero["near_duplicates.cross_split_text_pairs"] = sum(crossing.values())
    if "reference_overlap" in report:
        overlap = report["reference_overlap"]["all"]
        for split in ("train", "validation"):
            zero[f"reference_overlap.{split}"] = overlap[split]["exact"]
    failed = [name for name, value in zero.items() if value]
    if not report["integrity"]["rows"]:
        failed.append("integrity.rows")
    if not report["processed_checksum_matches_manifest"]:
        failed.append("processed_checksum_matches_manifest")
    return failed


def analyse(frame: pd.DataFrame) -> dict:
    return {
        "integrity": integrity(frame),
        "class_distribution": class_distribution(frame),
        "pairs": pair_report(frame),
        "duplicates": duplicate_report(frame),
        "near_duplicates": near_report(frame),
        "pair_member_similarity": member_similarity(frame),
        "words_per_class": {
            name: length_summary(part["text"])
            for name, part in frame.groupby("label_name")
        },
        "surface_signals": surface_signals(frame),
        "exclusive_markers": exclusive_markers(frame),
    }


def audit(corpus: str, specification: dict) -> dict:
    ensure_raw(specification, RAW_DIR / corpus)
    directory = PROCESSED_DIR / corpus
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    frame = read_examples(directory / "examples.jsonl")
    report = {"corpus": corpus, **analyse(frame)}
    report["processed_checksum_matches_manifest"] = (
        file_sha256(directory / "examples.jsonl") == manifest["processed_sha256"]
    )
    report["exclusions_in_pairs"] = manifest["exclusions_in_pairs"]
    reference = specification.get("evaluation_for")
    if reference:
        other = read_examples(PROCESSED_DIR / reference / "examples.jsonl")
        report["reference_overlap"] = reference_overlap(frame, other)
    report["failures"] = failures(report, specification["author_splits"])
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / f"{corpus}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.audit")
    parser.add_argument("--corpus", default="all")
    options = parser.parse_args(arguments)
    config = load_config()
    failed = False
    for corpus in selected_corpora(config, options.corpus):
        report = audit(corpus, config["corpora"][corpus])
        print(corpus, "FAIL " + ", ".join(report["failures"]) if report["failures"] else "OK")
        failed = failed or bool(report["failures"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

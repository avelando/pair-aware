import argparse
import json
import sys
from itertools import combinations

import pandas as pd

from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.download import file_sha256, tree_sha256
from pair_aware.data.grouping import NEAR_THRESHOLD, near_duplicates
from pair_aware.data.overlap import LONG_PASSAGE_SHINGLES, PASSAGE_THRESHOLD, score_links
from pair_aware.data.reference import comparison_report, development_overlap, internal_test_overlap
from pair_aware.data.storage import partition_path, read_examples, write_report
from pair_aware.data.text import loose_key, model_input
from pair_aware.paths import AUDIT_DIR, MANIFEST_DIR, RAW_DIR
from pair_aware.schema import NEGATIVE, PAIR_TYPES, POSITIVE, SPLITS, rows_signature


def integrity(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "duplicate_example_ids": int(frame["example_id"].duplicated().sum()),
        "empty_ids": sum(
            int(frame[column].fillna("").eq("").sum()) for column in ("example_id", "pair_id", "group_id")
        ),
        "empty_texts": int(frame["text"].fillna("").str.strip().eq("").sum()) if len(frame) else 0,
        "unknown_splits": int((~frame["split"].isin(SPLITS)).sum()),
        "unknown_pair_types": int((~frame["pair_type"].isin(PAIR_TYPES)).sum()),
        "unknown_labels": int((~frame["label"].isin([NEGATIVE, POSITIVE])).sum()),
    }


def pair_report(frame: pd.DataFrame) -> dict:
    grouped = frame.groupby("pair_id")
    sizes = grouped.size()
    positives = frame["label"].eq(POSITIVE).groupby(frame["pair_id"]).sum()
    negatives = frame["label"].eq(NEGATIVE).groupby(frame["pair_id"]).sum()
    return {
        "pairs": len(sizes),
        "pairs_without_two_members": int((sizes != 2).sum()),
        "pairs_without_one_positive_and_one_negative": int(((sizes != 2) | (positives != 1) | (negatives != 1)).sum()),
        "pairs_crossing_splits": int((grouped["split"].nunique() > 1).sum()),
        "pairs_crossing_groups": int((grouped["group_id"].nunique() > 1).sum()),
        "groups": int(frame["group_id"].nunique()),
        "groups_crossing_splits": int((frame.groupby("group_id")["split"].nunique() > 1).sum()),
    }


def class_distribution(frame: pd.DataFrame) -> dict:
    report: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    for split, part in frame.groupby("split"):
        report[str(split)] = {str(name): int(count) for name, count in part["label_name"].value_counts().items()}
    return report


def duplicate_report(frame: pd.DataFrame, lowercase: bool) -> dict:
    inputs = frame["text"].fillna("").map(lambda text: model_input(text, lowercase))
    loose = frame.groupby(frame["text"].fillna("").map(loose_key))
    return {
        "repeated_model_inputs_within_split": int(
            pd.DataFrame({"input": inputs, "split": frame["split"]}).duplicated().sum()
        ),
        "contradictory_model_inputs": int((frame.groupby(inputs)["label"].nunique() > 1).sum()),
        "loose_keys_crossing_splits": int((loose["split"].nunique() > 1).sum()),
        "loose_keys_crossing_groups": int((loose["group_id"].nunique() > 1).sum()),
    }


def near_report(frame: pd.DataFrame) -> dict:
    texts = frame["text"].fillna("").map(loose_key).tolist()
    splits = frame["split"].tolist()
    pairs = frame["pair_id"].tolist()
    labels = frame["label"].tolist()
    crossing = {f"{a}-{b}": 0 for a, b in combinations(SPLITS, 2)}
    within, different_labels = 0, 0
    affected: set[int] = set()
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


def shared_passage_report(frame: pd.DataFrame) -> dict:
    keys = {split: frame.loc[frame["split"] == split, "text"].map(loose_key).tolist() for split in SPLITS}
    crossing = {}
    for left, right in combinations(SPLITS, 2):
        links, maximum = score_links(keys[left], keys[right], passage=True)
        long, _ = score_links(keys[left], keys[right], passage=True, minimum_shared=LONG_PASSAGE_SHINGLES)
        crossing[f"{left}-{right}"] = {
            "text_pairs": len(links),
            "long_passage_text_pairs": len(long),
            "max_containment": maximum,
        }
    return {"threshold": PASSAGE_THRESHOLD, "cross_split": crossing}


def failures(report: dict) -> list[str]:
    zero = {
        **{f"integrity.{k}": v for k, v in report["integrity"].items() if k != "rows"},
        **{f"pairs.{k}": v for k, v in report["pairs"].items() if k not in ("pairs", "groups")},
        **{f"duplicates.{k}": v for k, v in report["duplicates"].items()},
        "near_duplicates.cross_split_text_pairs": sum(report["near_duplicates"]["cross_split_text_pairs"].values()),
    }
    if "reference_development_overlap" in report:
        zero["reference_development_overlap"] = report["reference_development_overlap"]["any_rule"]
    failed = [name for name, value in zero.items() if value]
    failed.extend(name for name, passed in report.get("checks", {}).items() if not passed)
    if not report["integrity"]["rows"]:
        failed.append("integrity.rows")
    return failed


def inspect_partitions(frame: pd.DataFrame, lowercase: bool) -> dict:
    return {
        "integrity": integrity(frame),
        "class_distribution": class_distribution(frame),
        "pairs": pair_report(frame),
        "duplicates": duplicate_report(frame, lowercase),
        "near_duplicates": near_report(frame),
    }


def check_raw(corpus: str, specification: dict, manifest: dict) -> dict[str, bool]:
    checksums = {}
    for entry in specification["files"]:
        name = entry["name"]
        path = RAW_DIR / corpus / name
        actual = tree_sha256(path) if path.is_dir() else file_sha256(path) if path.is_file() else None
        checksums[f"raw_checksum.{name}"] = actual == entry["sha256"] == manifest["raw_sha256"].get(name)
    return checksums


def manifest_checks(
    corpus: str, frames: dict[str, pd.DataFrame], specification: dict, manifest: dict, report: dict
) -> dict:
    labels = dict(zip((POSITIVE, NEGATIVE), specification["label_names"]))
    return {
        **check_raw(corpus, specification, manifest),
        **{
            f"partition_checksum.{split}": file_sha256(partition_path(corpus, split))
            == manifest["partition_sha256"].get(split)
            for split in SPLITS
        },
        **{
            f"rows_signature.{split}": rows_signature(part) == manifest["rows_sha256"].get(split)
            for split, part in frames.items()
        },
        **{f"partition_membership.{split}": bool((part["split"] == split).all()) for split, part in frames.items()},
        **{
            f"partition_metadata.{split}": bool(
                part["corpus"].eq(corpus).all()
                and part["language"].eq(specification["language"]).all()
                and part["pair_type"].eq(specification["pair_type"]).all()
                and part["label"].map(labels).eq(part["label_name"]).all()
            )
            for split, part in frames.items()
        },
        "class_distribution_matches_manifest": report["class_distribution"] == manifest["counts"],
        "pair_count_matches_manifest": report["pairs"]["pairs"] == manifest["kept_pairs"],
        "group_count_matches_manifest": report["pairs"]["groups"] == manifest["grouping"]["groups"],
        "exclusions_match_manifest": manifest["raw_pairs"]
        == manifest["kept_pairs"] + sum(manifest["exclusions_in_pairs"].values()),
    }


def audit(corpus: str, specification: dict) -> dict:
    manifest = json.loads((MANIFEST_DIR / f"{corpus}.json").read_text(encoding="utf-8"))
    frames = {split: read_examples(partition_path(corpus, split)) for split in SPLITS}
    frame = pd.concat(list(frames.values()), ignore_index=True)
    report = {"corpus": corpus, **inspect_partitions(frame, specification.get("lowercase_input", False))}
    report["checks"] = manifest_checks(corpus, frames, specification, manifest, report)
    report["exclusions_in_pairs"] = manifest["exclusions_in_pairs"]
    report["shared_passages"] = shared_passage_report(frame)
    if not specification["author_splits"]:
        report["checks"]["no_long_passage_crosses_splits"] = not any(
            counts["long_passage_text_pairs"] for counts in report["shared_passages"]["cross_split"].values()
        )
    reference = specification.get("evaluation_for")
    if reference:
        development = development_overlap(frame["text"].map(loose_key).tolist(), reference)
        report["reference_development_overlap"] = comparison_report(development, set(range(len(frame))))
        edited = manifest["edited_example_ids"]
        test, overlap_ids = internal_test_overlap(frame, reference, edited)
        report["reference_test_overlap"] = test
        report["checks"]["reference_test_overlap_matches_manifest"] = (
            overlap_ids == manifest["reference_test_overlap_example_ids"] and test == manifest["reference_test_overlap"]
        )
        report["checks"]["edited_members_match_manifest"] = sorted(edited) == sorted(
            frame.loc[frame["example_id"].str.endswith((".contrast", ".simplified")), "example_id"]
        )
    report["failures"] = failures(report)
    write_report(AUDIT_DIR / f"{corpus}.json", report)
    return report


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.audit")
    parser.add_argument("--corpus", default="all")
    options = parser.parse_args(arguments)
    config = load_config()
    failed = False
    for corpus in selected_corpora(config, options.corpus):
        report = audit(corpus, config["corpora"][corpus])
        print(corpus, "FAIL " + ", ".join(report["failures"]) if report["failures"] else "OK", flush=True)
        failed = failed or bool(report["failures"])
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

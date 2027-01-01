import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from pair_aware.data.clean import clean_pairs, loose_keys
from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.download import ensure_raw, file_sha256
from pair_aware.data.grouping import (
    build_groups,
    group_digest,
    near_duplicates,
)
from pair_aware.data.overlap import LONG_PASSAGE_SHINGLES, score_links
from pair_aware.data.readers import READERS
from pair_aware.data.records import RawPair
from pair_aware.data.reference import edited_example_ids, exclude_reference_overlap, internal_test_overlap
from pair_aware.data.split import SPLIT_SEED, split_groups
from pair_aware.data.storage import partition_path, write_examples, write_report
from pair_aware.data.text import NORMALIZATION
from pair_aware.paths import MANIFEST_DIR, RAW_DIR
from pair_aware.schema import (
    EXAMPLE_COLUMNS,
    NEGATIVE,
    POSITIVE,
    SPLITS,
    Example,
    rows_signature,
)


def near_links(pairs: list[RawPair]) -> list[tuple[int, int]]:
    texts = [key for pair in pairs for key in loose_keys(pair)]
    found = near_duplicates(texts)
    return [(left // 2, right // 2) for left, right in found if left // 2 != right // 2]


def passage_links(pairs: list[RawPair]) -> list[tuple[int, int]]:
    texts = [key for pair in pairs for key in loose_keys(pair)]
    found, _ = score_links(texts, texts, passage=True, minimum_shared=LONG_PASSAGE_SHINGLES)
    return sorted({(left // 2, right // 2) for left, right in found if left // 2 < right // 2})


def crossing_pairs(pairs: list[RawPair]) -> set[int]:
    priority = {"train": 0, "validation": 1, "test": 2}
    crossing = [(left, right) for left, right in near_links(pairs) if pairs[left].split != pairs[right].split]
    return {min(link, key=lambda index: priority[str(pairs[index].split)]) for link in crossing}


def drop_near_overlap(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    if any(pair.split is None for pair in pairs):
        return pairs
    removed = crossing_pairs(pairs)
    while removed:
        for index in removed:
            excluded[f"{pairs[index].split}_near_duplicates_heldout"] += 1
        pairs = [pair for index, pair in enumerate(pairs) if index not in removed]
        removed = crossing_pairs(pairs)
    return pairs


def family_links(pairs: list[RawPair]) -> list[tuple[int, int]]:
    first: dict[str, int] = {}
    links = [(first.setdefault(pair.family, index), index) for index, pair in enumerate(pairs) if pair.family]
    return [(left, right) for left, right in links if left != right]


def assign_groups(pairs: list[RawPair]) -> tuple[list[str], list[str], dict]:
    pair_keys = [loose_keys(pair) for pair in pairs]
    authored = all(pair.split is not None for pair in pairs)
    near = [(left, right) for left, right in near_links(pairs) if pairs[left].split == pairs[right].split]
    passages = [(left, right) for left, right in passage_links(pairs) if pairs[left].split == pairs[right].split]
    groups = build_groups(pair_keys, near + passages + family_links(pairs))
    digests = [""] * len(pairs)
    for group in groups:
        digest = group_digest(pair_keys, group)
        for index in group:
            digests[index] = digest
    if authored:
        splits = [pair.split for pair in pairs if pair.split is not None]
    else:
        assignment = split_groups(digests)
        splits = [assignment[digest] for digest in digests]
    summary = {
        "groups": len(groups),
        "groups_with_several_pairs": sum(len(group) > 1 for group in groups),
        "largest_group_pairs": max(map(len, groups), default=0),
        "near_duplicate_links_merged": len(near),
        "shared_passage_links_merged": len(passages),
    }
    return digests, splits, summary


def to_examples(
    corpus: str,
    specification: dict,
    pairs: list[RawPair],
    digests: list[str],
    splits: list[str],
) -> list[Example]:
    positive_name, negative_name = specification["label_names"]
    examples = []
    for pair, digest, split in zip(pairs, digests, splits):
        for member, label, name in (
            (pair.positive, POSITIVE, positive_name),
            (pair.negative, NEGATIVE, negative_name),
        ):
            examples.append(
                Example(
                    example_id=f"{corpus}:{member.key}",
                    corpus=corpus,
                    language=specification["language"],
                    variety=member.variety,
                    pair_id=f"{corpus}:{pair.key}",
                    group_id=f"{corpus}:g{digest[:20]}",
                    pair_type=specification["pair_type"],
                    text=member.text,
                    label=label,
                    label_name=name,
                    split=split,
                )
            )
    return examples


def count_examples(examples: list[Example]) -> dict:
    counts: dict[str, Counter] = {split: Counter() for split in SPLITS}
    for example in examples:
        counts[example.split][example.label_name] += 1
    return {split: dict(sorted(counter.items())) for split, counter in counts.items()}


def count_varieties(examples: list[Example]) -> dict:
    counts = Counter(f"{example.split}/{example.variety}" for example in examples if example.variety)
    return dict(sorted(counts.items()))


def process(corpus: str, specification: dict, directory: Path) -> tuple[list[Example], dict]:
    raw_pairs = READERS[corpus](directory, specification)
    pairs, excluded = clean_pairs(raw_pairs, specification.get("lowercase_input", False))
    reference = specification.get("evaluation_for")
    development: dict = {}
    if reference:
        pairs, development = exclude_reference_overlap(pairs, reference, excluded)
    pairs = drop_near_overlap(pairs, excluded)
    digests, splits, grouping = assign_groups(pairs)
    examples = to_examples(corpus, specification, pairs, digests, splits)
    report = {
        "raw_pairs": len(raw_pairs),
        "kept_pairs": len(pairs),
        "exclusions_in_pairs": dict(sorted(excluded.items())),
        "counts": count_examples(examples),
        "variety_counts": count_varieties(examples),
        "grouping": grouping,
    }
    if reference:
        edited_ids = edited_example_ids(corpus, pairs)
        frame = pd.DataFrame([asdict(example) for example in examples], columns=EXAMPLE_COLUMNS)
        test, test_ids = internal_test_overlap(frame, reference, edited_ids)
        report.update(
            {
                "evaluation_for": reference,
                "reference_development_overlap": development,
                "reference_test_overlap": test,
                "edited_example_ids": edited_ids,
                "reference_test_overlap_example_ids": test_ids,
            }
        )
    return examples, report


def prepare(corpus: str, specification: dict) -> dict:
    directory = RAW_DIR / corpus
    checksums = ensure_raw(specification, directory)
    examples, report = process(corpus, specification, directory)
    partition_sha256, rows_sha256 = {}, {}
    columns = ["example_id", "pair_id", "label"]
    for split in SPLITS:
        output = partition_path(corpus, split)
        selected = [example for example in examples if example.split == split]
        write_examples(selected, output)
        rows_sha256[split] = rows_signature(pd.DataFrame([asdict(example) for example in selected], columns=columns))
        partition_sha256[split] = file_sha256(output)
    authored = specification["author_splits"]
    manifest = {
        "corpus": corpus,
        "source": specification["source"],
        "revision": specification["revision"],
        "licence": specification["licence"],
        "language": specification["language"],
        "pair_type": specification["pair_type"],
        "normalization": NORMALIZATION,
        "lowercase_input": specification.get("lowercase_input", False),
        "split_rule": "author partitions"
        if authored
        else f"70/10/20 over groups, seed {SPLIT_SEED}, near-duplicate, shared-passage and source-document links",
        "raw_sha256": checksums,
        **report,
        "partition_sha256": partition_sha256,
        "rows_sha256": rows_sha256,
    }
    write_report(MANIFEST_DIR / f"{corpus}.json", manifest)
    return manifest


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.prepare")
    parser.add_argument("--corpus", default="all")
    options = parser.parse_args(arguments)
    config = load_config()
    for corpus in selected_corpora(config, options.corpus):
        manifest = prepare(corpus, config["corpora"][corpus])
        summary = {key: manifest[key] for key in ("raw_pairs", "kept_pairs", "exclusions_in_pairs", "counts")}
        print(corpus, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

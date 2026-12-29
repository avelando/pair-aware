import argparse
import json
from collections import Counter
from pathlib import Path

from pair_aware.data.clean import clean_pairs, keys
from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.download import ensure_raw, file_sha256
from pair_aware.data.grouping import (
    NEAR_THRESHOLD,
    build_groups,
    group_digest,
    near_duplicates,
)
from pair_aware.data.readers import READERS
from pair_aware.data.records import RawPair
from pair_aware.data.split import SPLIT_SEED, split_groups
from pair_aware.data.text import NORMALIZATION, text_key
from pair_aware.paths import PROCESSED_DIR, RAW_DIR
from pair_aware.schema import (
    NEGATIVE,
    POSITIVE,
    Example,
    read_examples,
    write_examples,
)


def near_links(pairs: list[RawPair]) -> list[tuple[int, int]]:
    texts = [key for pair in pairs for key in keys(pair)]
    found = near_duplicates(texts)
    return [(left // 2, right // 2) for left, right in found if left // 2 != right // 2]


def crossing_pairs(pairs: list[RawPair]) -> set[int]:
    priority = {"train": 0, "validation": 1, "test": 2}
    crossing = [
        (left, right)
        for left, right in near_links(pairs)
        if pairs[left].split != pairs[right].split
    ]
    return {min(link, key=lambda index: priority[pairs[index].split]) for link in crossing}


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


def assign_groups(pairs: list[RawPair]) -> tuple[list[str], list[str], dict]:
    pair_keys = [keys(pair) for pair in pairs]
    authored = all(pair.split is not None for pair in pairs)
    links = [] if authored else near_links(pairs)
    groups = build_groups(pair_keys, links)
    digests = [""] * len(pairs)
    for group in groups:
        digest = group_digest(pair_keys, group)
        for index in group:
            digests[index] = digest
    if authored:
        splits = [pair.split for pair in pairs]
    else:
        assignment = split_groups(digests)
        splits = [assignment[digest] for digest in digests]
    summary = {
        "groups": len(groups),
        "groups_with_several_pairs": sum(len(group) > 1 for group in groups),
        "largest_group_pairs": max(map(len, groups), default=0),
        "near_duplicate_links_merged": len(links),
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


def drop_reference_overlap(
    pairs: list[RawPair], reference: set[str], excluded: Counter, name: str
) -> list[RawPair]:
    kept = [pair for pair in pairs if not reference.intersection(keys(pair))]
    if len(kept) < len(pairs):
        excluded[f"overlaps_{name}_development"] += len(pairs) - len(kept)
    return kept


def development_keys(corpus: str) -> set[str]:
    path = PROCESSED_DIR / corpus / "examples.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Prepare {corpus} first: {path} is missing")
    frame = read_examples(path)
    return {text_key(text) for text in frame[frame["split"] != "test"]["text"]}


def count_examples(examples: list[Example]) -> dict:
    counts: dict[str, Counter] = {}
    for example in examples:
        counts.setdefault(example.split, Counter())[example.label_name] += 1
    return {split: dict(sorted(counter.items())) for split, counter in counts.items()}


def count_varieties(examples: list[Example]) -> dict:
    counts = Counter(
        f"{example.split}/{example.variety}" for example in examples if example.variety
    )
    return dict(sorted(counts.items()))


def process(corpus: str, specification: dict, directory: Path) -> tuple[list, dict]:
    raw_pairs = READERS[corpus](directory, specification)
    pairs, excluded = clean_pairs(raw_pairs)
    reference = specification.get("evaluation_for")
    if reference:
        pairs = drop_reference_overlap(
            pairs, development_keys(reference), excluded, reference
        )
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
    return examples, report


def prepare(corpus: str, specification: dict) -> dict:
    directory = RAW_DIR / corpus
    checksums = ensure_raw(specification, directory)
    examples, report = process(corpus, specification, directory)
    output = PROCESSED_DIR / corpus / "examples.jsonl"
    write_examples(examples, output)
    authored = specification["author_splits"]
    manifest = {
        "corpus": corpus,
        "source": specification["source"],
        "revision": specification["revision"],
        "licence": specification["licence"],
        "language": specification["language"],
        "pair_type": specification["pair_type"],
        "normalization": NORMALIZATION,
        "split_rule": "author partitions"
        if authored
        else f"70/10/20 over groups, seed {SPLIT_SEED}, "
        f"near-duplicate threshold {NEAR_THRESHOLD}",
        "raw_sha256": checksums,
        **report,
        "processed_sha256": file_sha256(output),
    }
    path = PROCESSED_DIR / corpus / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.prepare")
    parser.add_argument("--corpus", default="all")
    options = parser.parse_args(arguments)
    config = load_config()
    for corpus in selected_corpora(config, options.corpus):
        manifest = prepare(corpus, config["corpora"][corpus])
        summary = {
            key: manifest[key]
            for key in ("raw_pairs", "kept_pairs", "exclusions_in_pairs", "counts")
        }
        print(corpus, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

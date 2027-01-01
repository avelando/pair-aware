import argparse
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from pair_aware.analysis.pair_values import compare_words, words
from pair_aware.data.config import load_config
from pair_aware.data.download import file_sha256
from pair_aware.data.storage import partition_path, read_examples, write_examples, write_report
from pair_aware.paths import MANIFEST_DIR
from pair_aware.results.loader import read_json
from pair_aware.schema import EXAMPLE_COLUMNS, NEGATIVE, POSITIVE, SPLITS, Example, rows_signature

HALVES = ("closest", "farthest")
WHOLE_CORPUS = ("exclusions_in_pairs", "grouping", "variety_counts")
QUOTATION_MARK = re.compile(r"[\"“”„«»]|(?<!\w)['‘’`]|['‘’`](?!\w)")
REPEATED_MARK = re.compile(r"([^\w\s])(?:\s*\1)+")
FINAL_MARKS = re.compile(r"[\W_]+$")
ANY_MARK = re.compile(r"[^\w\s]|_")

RULES: dict[str, Callable[[str], str]] = {
    "capitalization": str.lower,
    "quotation_marks": lambda text: QUOTATION_MARK.sub(" ", text),
    "repeated_punctuation": lambda text: REPEATED_MARK.sub(r"\1", text.replace("…", ".")),
    "final_punctuation": lambda text: FINAL_MARKS.sub("", text),
    "all_punctuation": lambda text: ANY_MARK.sub(" ", text),
}


def neutralize(text: str, rules: Sequence[str]) -> str:
    for name in rules:
        text = RULES[name](text)
    return " ".join(text.split())


def convert(frame: pd.DataFrame, variant: str, rules: Sequence[str]) -> list[Example]:
    texts = frame["text"].map(lambda text: neutralize(text, rules))
    if texts.eq("").any():
        raise ValueError(f"{variant} would have empty texts")
    converted = frame.assign(corpus=variant, text=texts)
    return [Example(*row) for row in converted[list(EXAMPLE_COLUMNS)].itertuples(index=False, name=None)]


def in_quarters(values: pd.Series) -> pd.Series:
    return (values.rank(method="first") - 1).floordiv(len(values) / 4).astype(int)


def training_half(frame: pd.DataFrame, half: str) -> set[str]:
    if half not in HALVES:
        raise ValueError(f"Unknown half: {half}")
    sides = [frame[frame["label"] == label].set_index("pair_id")["text"].sort_index() for label in (POSITIVE, NEGATIVE)]
    pairs = pd.DataFrame([compare_words(*texts) for texts in zip(*sides)], index=sides[0].index)
    pairs["length"] = [len(words(left)) + len(words(right)) for left, right in zip(*sides)]
    pairs["group"] = frame.drop_duplicates("pair_id").set_index("pair_id")["group_id"]
    groups = pairs.groupby("group").agg(
        share=("edited_share", "mean"), length=("length", "mean"), pairs=("length", "size")
    )
    chosen: set[str] = set()
    for _, members in groups.groupby(in_quarters(groups["length"])):
        ordered = members.sort_index().sort_values("share", kind="stable")
        middle = ordered["pairs"].cumsum() - ordered["pairs"] / 2
        near = middle <= ordered["pairs"].sum() / 2
        chosen |= set(ordered.index[near if half == "closest" else ~near])
    return chosen


def build(variant: str, entry: dict, manifests: Path = MANIFEST_DIR) -> dict:
    source, rules, half = entry["variant_of"], entry.get("neutralize", []), entry.get("training_half")
    unknown = sorted(set(rules) - set(RULES))
    if unknown:
        raise ValueError(f"Unknown rules: {unknown}")
    original = read_json(manifests / f"{source}.json")
    hashes, changed, rows, counts = {}, {}, {}, {}
    for split in SPLITS:
        path = partition_path(source, split)
        if file_sha256(path) != original["partition_sha256"][split]:
            raise ValueError(f"{source}/{split} differs from its manifest")
        frame = read_examples(path)
        if half and split == "train":
            frame = frame[frame["group_id"].isin(training_half(frame, half))].reset_index(drop=True)
        examples = convert(frame, variant, rules)
        rows[split] = rows_signature(pd.DataFrame([vars(example) for example in examples]))
        if rows[split] != original["rows_sha256"][split] and not (half and split == "train"):
            raise ValueError(f"{variant}/{split} does not keep the examples of {source}")
        counts[split] = dict(sorted(Counter(example.label_name for example in examples).items()))
        output = partition_path(variant, split)
        write_examples(examples, output)
        hashes[split] = file_sha256(output)
        changed[split] = sum(example.text != text for example, text in zip(examples, frame["text"]))
    kept = sum(sum(classes.values()) for classes in counts.values()) // 2
    described = (
        {"training_half": half, "counts": counts, "source_kept_pairs": original["kept_pairs"], "kept_pairs": kept}
        if half
        else {}
    )
    manifest = {
        **{name: value for name, value in original.items() if not (half and name in WHOLE_CORPUS)},
        "corpus": variant,
        "variant_of": source,
        **(described if half else {"neutralize": list(rules)}),
        "source_partition_sha256": original["partition_sha256"],
        "changed_texts": changed,
        "partition_sha256": hashes,
        "rows_sha256": rows,
    }
    write_report(manifests / f"{variant}.json", manifest)
    return manifest


def main(arguments: list[str] | None = None) -> None:
    variants = load_config().get("variants") or {}
    parser = argparse.ArgumentParser(prog="python -m pair_aware.data.variant")
    parser.add_argument("variant", choices=variants)
    options = parser.parse_args(arguments)
    manifest = build(options.variant, variants[options.variant])
    print(options.variant, "changed texts", manifest["changed_texts"], flush=True)


if __name__ == "__main__":
    main()

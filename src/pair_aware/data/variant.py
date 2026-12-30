import argparse
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from pair_aware.data.config import load_config
from pair_aware.data.download import file_sha256
from pair_aware.data.storage import partition_path, read_examples, write_examples, write_report
from pair_aware.paths import MANIFEST_DIR
from pair_aware.results.loader import read_json
from pair_aware.schema import EXAMPLE_COLUMNS, SPLITS, Example, rows_signature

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


def build(variant: str, entry: dict, manifests: Path = MANIFEST_DIR) -> dict:
    source, rules = entry["variant_of"], entry["neutralize"]
    unknown = sorted(set(rules) - set(RULES))
    if unknown:
        raise ValueError(f"Unknown rules: {unknown}")
    original = read_json(manifests / f"{source}.json")
    hashes, changed = {}, {}
    for split in SPLITS:
        path = partition_path(source, split)
        if file_sha256(path) != original["partition_sha256"][split]:
            raise ValueError(f"{source}/{split} differs from its manifest")
        frame = read_examples(path)
        examples = convert(frame, variant, rules)
        if rows_signature(pd.DataFrame([vars(example) for example in examples])) != original["rows_sha256"][split]:
            raise ValueError(f"{variant}/{split} does not keep the examples of {source}")
        output = partition_path(variant, split)
        write_examples(examples, output)
        hashes[split] = file_sha256(output)
        changed[split] = sum(example.text != text for example, text in zip(examples, frame["text"]))
    manifest = {
        **original,
        "corpus": variant,
        "variant_of": source,
        "neutralize": list(rules),
        "source_partition_sha256": original["partition_sha256"],
        "changed_texts": changed,
        "partition_sha256": hashes,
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

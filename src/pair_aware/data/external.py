import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from pair_aware.data.config import load_config
from pair_aware.data.download import ensure_raw, file_sha256
from pair_aware.data.overlap import RULES, compare
from pair_aware.data.storage import partition_path, write_examples, write_report
from pair_aware.data.text import NORMALIZATION, clean_text, loose_key
from pair_aware.paths import MANIFEST_DIR, RAW_DIR
from pair_aware.schema import NEGATIVE, POSITIVE, UNPAIRED, Example, load_development, rows_signature

SAMPLE_SEED = 20261230
RESERVE = 1.3


def read_raw(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, keep_default_na=False)


def labelled(raw: pd.DataFrame, entry: dict) -> pd.DataFrame:
    values = raw[entry["label_column"]].astype(float)
    frame = pd.DataFrame({"row": range(len(raw)), "text": raw[entry["text_column"]].fillna("").map(clean_text)})
    frame["label"] = values.ge(entry["positive_from"]).map({True: POSITIVE, False: NEGATIVE}).to_numpy()
    return frame[(values.ge(entry["positive_from"]) | values.le(entry["negative_up_to"])).to_numpy()]


def candidates(raw: pd.DataFrame, entry: dict) -> tuple[pd.DataFrame, Counter]:
    kept = labelled(raw, entry)
    removed = Counter(without_clear_label=len(raw) - len(kept))
    low, high = entry.get("words", (1, float("inf")))
    within = kept["text"].str.split().str.len().between(low, high)
    removed["outside_length_limits"] = int((~within).sum())
    kept = kept[within]
    keys = kept["text"].map(loose_key)
    contradictory = kept.groupby(keys)["label"].transform("nunique") > 1
    repeated = keys.duplicated() & ~contradictory
    removed["contradictory_labels"], removed["repeated_texts"] = int(contradictory.sum()), int(repeated.sum())
    return kept[~contradictory & ~repeated], removed


def draw(frame: pd.DataFrame, size: int, known: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    shuffled = frame.sort_values("row").sample(frac=1, random_state=SAMPLE_SEED)
    pool = shuffled.groupby("label").head(int(size * RESERVE)).reset_index(drop=True)
    found = compare(pool["text"].map(loose_key).tolist(), [loose_key(text) for text in known]).indices()
    clean = pool.drop(index=sorted(set().union(*found.values())))
    chosen = clean.groupby("label").head(size)
    if chosen["label"].value_counts().reindex([NEGATIVE, POSITIVE], fill_value=0).min() < size:
        raise ValueError(f"Fewer than {size} texts without overlap in a class")
    return chosen.sort_values("row"), {rule: len(found[rule]) for rule in RULES}


def to_examples(name: str, entry: dict, chosen: pd.DataFrame) -> list[Example]:
    names = dict(zip((POSITIVE, NEGATIVE), entry["label_names"]))
    return [
        Example(
            example_id=f"{name}:{row}",
            corpus=name,
            language=entry["language"],
            variety="",
            pair_id=f"{name}:{row}",
            group_id=f"{name}:{row}",
            pair_type=UNPAIRED,
            text=text,
            label=label,
            label_name=names[label],
            split="test",
        )
        for row, text, label in chosen[["row", "text", "label"]].itertuples(index=False, name=None)
    ]


def build(name: str, entry: dict, raw_dir: Path = RAW_DIR, manifests: Path = MANIFEST_DIR) -> dict:
    checksums = ensure_raw(entry, raw_dir / name)
    raw = read_raw(raw_dir / name / entry["files"][0]["name"])
    frame, removed = candidates(raw, entry)
    known = pd.concat(load_development(entry["evaluation_for"]))["text"].tolist()
    chosen, overlap = draw(frame, entry["texts_per_class"], known)
    examples = to_examples(name, entry, chosen)
    output = partition_path(name, "test")
    write_examples(examples, output)
    manifest = {
        "corpus": name,
        **{key: entry[key] for key in ("source", "revision", "licence", "language", "evaluation_for")},
        "pair_type": UNPAIRED,
        "normalization": NORMALIZATION,
        "label_rule": {key: entry[key] for key in ("label_column", "positive_from", "negative_up_to")},
        "word_limits": entry.get("words"),
        "sample_seed": SAMPLE_SEED,
        "raw_sha256": checksums,
        "raw_texts": len(raw),
        "removed_texts": dict(removed),
        "eligible_texts": len(frame),
        "removed_for_overlap_with_development": overlap,
        "counts": {"test": dict(sorted(Counter(example.label_name for example in examples).items()))},
        "partition_sha256": {"test": file_sha256(output)},
        "rows_sha256": {"test": rows_signature(pd.DataFrame([vars(example) for example in examples]))},
    }
    write_report(manifests / f"{name}.json", manifest)
    return manifest


def main(arguments: list[str] | None = None) -> None:
    sets = load_config().get("external") or {}
    parser = argparse.ArgumentParser(prog="python -m pair_aware.data.external")
    parser.add_argument("name", choices=[*sets, "all"])
    options = parser.parse_args(arguments)
    for name in sets if options.name == "all" else [options.name]:
        manifest = build(name, sets[name])
        shown = ("removed_texts", "removed_for_overlap_with_development", "counts")
        print(name, {key: manifest[key] for key in shown}, flush=True)


if __name__ == "__main__":
    main()

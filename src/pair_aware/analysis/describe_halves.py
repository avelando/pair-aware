import argparse
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pair_aware.analysis.pair_values import MEASURES, original_pairs, pair_values, words
from pair_aware.analysis.third_stage import CLOSENESS, HALVES, SOURCES
from pair_aware.experiments.inputs import model_frame
from pair_aware.experiments.yamlfile import read_yaml
from pair_aware.pairing.embeddings import embed_texts
from pair_aware.paths import ARTIFACTS_DIR, CONFIG_DIR, DEVELOPMENT_DIR, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.schema import load_development

EDITS = ("replace", "insert", "delete")
SAMPLE_SEED = 7
Embed = Callable[[list[str]], np.ndarray]


def edit_types(negative: str, positive: str) -> dict[str, int]:
    counts = dict.fromkeys(EDITS, 0)
    matcher = SequenceMatcher(None, words(negative), words(positive), autojunk=False)
    for kind, left, left_end, right, right_end in matcher.get_opcodes():
        removed, added = left_end - left, right_end - right
        if kind != "equal":
            counts["replace"] += min(removed, added)
            counts["delete"] += max(removed - added, 0)
            counts["insert"] += max(added - removed, 0)
    return counts


def describe_pairs(training: pd.DataFrame, embed: Embed) -> pd.DataFrame:
    values = pair_values(training, original_pairs(training), embed(training["text"].tolist()))
    texts = training.set_index("example_id")["text"]
    sides = {name: texts.loc[values[f"{name}_id"]].tolist() for name in ("positive", "negative")}
    edits = pd.DataFrame([edit_types(*pair) for pair in zip(sides["negative"], sides["positive"])])
    sizes = {f"{name}_words": [len(words(text)) for text in members] for name, members in sides.items()}
    return values.assign(**sizes, **{name: edits[name] for name in EDITS})


def distinct_words(tokens: list[str], size: int) -> int:
    chosen = np.random.default_rng(SAMPLE_SEED).permutation(len(tokens))[:size]
    return len({tokens[index] for index in chosen})


def half_rows(training: pd.DataFrame, pairs: pd.DataFrame, sampled: int) -> dict[str, float]:
    tokens = [word for text in training["text"] for word in words(text)]
    changed = pairs[list(EDITS)].sum()
    difference = pairs["positive_words"] - pairs["negative_words"]
    sizes = training["text"].map(lambda text: len(words(text)))
    rows = {
        "pairs": len(pairs),
        "groups": training["group_id"].nunique(),
        "positive share of texts": training["label"].mean(),
        "positive words per text": pairs["positive_words"].mean(),
        "negative words per text": pairs["negative_words"].mean(),
        "share of pairs with a longer positive text": (difference > 0).mean(),
        "share of pairs with a shorter positive text": (difference < 0).mean(),
        "ROC-AUC of length for the class": roc_auc_score(training["label"], sizes),
        "words": len(tokens),
        "distinct words": len(set(tokens)),
        f"distinct words in {sampled} sampled words": distinct_words(tokens, sampled),
    }
    rows |= {f"share of edits: {name}": changed[name] / changed.sum() for name in EDITS}
    varieties = training["variety"].value_counts(normalize=True)
    return rows | {f"variety {name}": share for name, share in varieties.items() if name}


def distribution(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    values = np.union1d(first, second)
    shares = [np.searchsorted(np.sort(side), values, side="right") / len(side) for side in (first, second)]
    return shares[0] - shares[1]


def comparison_rows(near: pd.DataFrame, far: pd.DataFrame) -> list[dict]:
    rows = []
    for name in (*MEASURES, "positive_words", "negative_words"):
        first, second = (table[name].to_numpy(dtype=float) for table in (near, far))
        spread = float(np.sqrt((first.var(ddof=1) + second.var(ddof=1)) / 2)) or np.nan
        rows.append(
            {
                "measure": name,
                f"{HALVES[0]}_mean": first.mean(),
                f"{HALVES[1]}_mean": second.mean(),
                f"{HALVES[0]}_median": np.median(first),
                f"{HALVES[1]}_median": np.median(second),
                "standardized_difference": (first.mean() - second.mean()) / spread,
                "ks_distance": float(np.abs(distribution(first, second)).max()),
            }
        )
    return rows


def describe(corpus: str, lowercase: bool, development: Path, embed: Embed) -> tuple[list[dict], list[dict]]:
    training = {half: model_frame(load_development(f"{corpus}_{half}", development)[0], lowercase) for half in HALVES}
    pairs = {half: describe_pairs(frame, embed) for half, frame in training.items()}
    sampled = min(sum(len(words(text)) for text in frame["text"]) for frame in training.values())
    found = {half: half_rows(training[half], pairs[half], sampled) for half in HALVES}
    names = list(dict.fromkeys(name for rows in found.values() for name in rows))
    composition = [
        {"dataset": corpus, "measure": name, **{half: found[half].get(name, 0.0) for half in HALVES}} for name in names
    ]
    compared = comparison_rows(*(pairs[half] for half in HALVES))
    return composition, [{"dataset": corpus, **row} for row in compared]


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.describe_halves")
    parser.add_argument("--development", type=Path, default=DEVELOPMENT_DIR)
    parser.add_argument("--store", type=Path, default=ARTIFACTS_DIR / "cache" / "pairs")
    parser.add_argument("--output", type=Path, default=SUPPLEMENTARY_DIR / "analysis" / CLOSENESS)
    options = parser.parse_args(arguments)
    settings = read_yaml(CONFIG_DIR / "corpora.yaml")["corpora"]
    parts = [
        describe(
            corpus,
            bool(settings[corpus].get("lowercase_input", False)),
            options.development,
            lambda texts: embed_texts(texts, options.store),
        )
        for corpus in SOURCES
    ]
    for name, index in (("halves_composition", 0), ("halves_pairs", 1)):
        frame = pd.DataFrame([row for part in parts for row in part[index]])
        write_atomic(options.output / f"{name}.csv", frame.to_csv(index=False).encode())
        print(f"{name}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

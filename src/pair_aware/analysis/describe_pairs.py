import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.pair_values import (
    BANDED,
    assign_bands,
    band_limits,
    edit_kinds,
    original_pairs,
    pair_values,
    recurring_edits,
    summarize,
)
from pair_aware.baselines.features import build_vectorizer
from pair_aware.baselines.parameters import resolve_parameters
from pair_aware.data.representation import vector_keys
from pair_aware.data.storage import read_examples
from pair_aware.data.text import loose_key
from pair_aware.experiments.inputs import model_frame
from pair_aware.experiments.yamlfile import read_yaml
from pair_aware.pairing.embeddings import embed_texts
from pair_aware.pairing.store import resolve_pairs
from pair_aware.paths import ARTIFACTS_DIR, CONFIG_DIR, DEVELOPMENT_DIR, EVALUATION_DIR, OFFICIAL_DIR, PROJECT_ROOT
from pair_aware.results.atomic import write_atomic
from pair_aware.schema import load_development, require_split

DATASETS = {name: name for name in ("puntuguese", "fakebr", "imdb_cad", "paradetox")} | {"imdb_contrast": "imdb_cad"}
THIRD_STAGE = {"multiblimp_pt": "multiblimp_pt", "porsimplessent": "porsimplessent", "museum_pt": "porsimplessent"}
LINKED = ("imdb_contrast",)
STRATEGIES = ("random", "similarity", "dissimilarity", "real")
PAIR_SEED = 13
COLLISION_MODEL = "linear_svm"

Embed = Callable[[list[str]], np.ndarray]


def opening(text: str) -> str | None:
    question, mark, _ = text.partition("?")
    return loose_key(question) if mark else None


def shared_openings(training: pd.DataFrame, test: pd.DataFrame) -> set[str]:
    known = set(training["text"].map(opening)) - {None}
    return set(test.loc[test["text"].map(opening).isin(known), "pair_id"])


def same_representation(training: pd.DataFrame, test: pd.DataFrame, settings: dict) -> set[str]:
    chosen = {name: settings[name] for name in ("ngram_range", "stop_words")}
    vectorizer = build_vectorizer(training, resolve_parameters(chosen))
    vectorizer.fit(training["text"])
    keys = pd.Series(vector_keys(vectorizer.transform(test["text"])), index=test["pair_id"].to_numpy())
    return {str(pair) for pair, members in keys.groupby(level=0) if members.nunique() == 1}


def linked_groups(test: pd.DataFrame, reference: pd.DataFrame) -> pd.Series:
    known = dict(zip(reference["text"].map(loose_key), reference["group_id"]))
    originals = test[test["example_id"].str.endswith(".original")]
    matches = originals.assign(reference=originals["text"].map(loose_key).map(known)).dropna(subset="reference")
    links = matches.drop_duplicates(["group_id", "reference"]).set_index("group_id")["reference"]
    if not links.index.is_unique or not links.is_unique:
        raise ValueError("Groups of the two sets do not match one to one")
    return links


def collision_settings(path: Path, corpus: str) -> dict:
    settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
    return next(row["values"] for row in settings if (row["corpus"], row["model"]) == (corpus, COLLISION_MODEL))


def yes_no(index: pd.Index, positive: set[str]) -> np.ndarray:
    return np.where(index.isin(positive), "yes", "no")


def describe_training(training: pd.DataFrame, store: Path, embed: Embed) -> tuple[pd.DataFrame, list[dict]]:
    vectors = embed(training["text"].tolist())
    rows, described = [], {}
    for strategy in STRATEGIES:
        pairs = resolve_pairs(training, strategy, PAIR_SEED, 1, store, require_prepared=True).tables[0]
        values = pair_values(training, pairs, vectors)
        rows += [{"strategy": strategy, **row} for row in summarize(values)]
        described[strategy] = values
    return described["real"], rows


def describe_test(
    test: pd.DataFrame, training: pd.DataFrame, limits: dict, settings: dict, embed: Embed
) -> pd.DataFrame:
    values = pair_values(test, original_pairs(test), embed(test["text"].tolist())).set_index("pair_id")
    values = values.join(assign_bands(values, limits).add_suffix("_band"))
    groups = test.drop_duplicates("pair_id").set_index("pair_id")["group_id"]
    return values.assign(
        group_id=groups.loc[values.index],
        recurring_edits=edit_kinds(test, recurring_edits(training)).loc[values.index],
        shared_opening=yes_no(values.index, shared_openings(training, test)),
        same_tfidf=yes_no(values.index, same_representation(training, test, settings)),
    )


def correlation_rows(values: pd.DataFrame, dataset: str, split: str) -> list[dict]:
    table = values[list(BANDED)].corr(method="spearman")
    return [
        {"dataset": dataset, "split": split, "first": first, "second": second, "spearman": table.loc[first, second]}
        for position, first in enumerate(BANDED)
        for second in BANDED[position + 1 :]
    ]


def describe(dataset: str, options: argparse.Namespace, embed: Embed) -> dict[str, list[dict]]:
    corpus, output = (DATASETS | THIRD_STAGE)[dataset], options.output / "pairs"
    lowercase = bool(read_yaml(CONFIG_DIR / "corpora.yaml")["corpora"][dataset].get("lowercase_input", False))
    training = model_frame(load_development(corpus, options.development)[0], lowercase)
    test = read_examples(options.evaluation / dataset / "test.jsonl")
    require_split(test, "test")
    test = model_frame(test, lowercase)
    original, strategies = describe_training(training, options.store, embed)
    limits = band_limits(original)
    values = describe_test(test, training, limits, collision_settings(options.traditional, corpus), embed)
    if dataset in LINKED:
        links = linked_groups(test, read_examples(options.evaluation / corpus / "test.jsonl"))
        values = values.assign(reference_group=values["group_id"].map(links).fillna(""))
    write_atomic(output / f"{dataset}.csv", values.reset_index().to_csv(index=False).encode())
    summary = [{"dataset": dataset, "split": "test", "strategy": "real", **row} for row in summarize(values)]
    if dataset == corpus:
        summary += [{"dataset": dataset, "split": "train", **row} for row in strategies]
    return {
        "summary": summary,
        "limits": [
            {"dataset": dataset, "measure": name, **dict(zip(("p25", "median", "p75"), limits[name]))}
            for name in BANDED
        ],
        "correlations": [
            *correlation_rows(values, dataset, "test"),
            *(correlation_rows(original, dataset, "train") if dataset == corpus else []),
        ],
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.describe_pairs")
    parser.add_argument("--dataset", choices=DATASETS | THIRD_STAGE, action="append")
    parser.add_argument("--development", type=Path, default=DEVELOPMENT_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--store", type=Path, default=ARTIFACTS_DIR / "cache" / "pairs")
    parser.add_argument("--traditional", type=Path, default=PROJECT_ROOT / "docs/selection/e4_traditional.json")
    parser.add_argument("--output", type=Path, default=OFFICIAL_DIR / "analysis")
    options = parser.parse_args(arguments)
    parts = [
        describe(name, options, lambda texts: embed_texts(texts, options.store)) for name in options.dataset or DATASETS
    ]
    for name in ("summary", "limits", "correlations"):
        frame = pd.DataFrame([row for part in parts for row in part[name]])
        write_atomic(options.output / "pairs" / f"{name}.csv", frame.to_csv(index=False).encode())
        print(f"{name}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

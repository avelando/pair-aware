import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pair_aware.analysis.compare import DRAWS, SEED, read_groups
from pair_aware.analysis.inference import estimate
from pair_aware.analysis.resampling import build_design, run_metrics
from pair_aware.analysis.surface import FEATURE_GROUPS, FEATURES, feature_table
from pair_aware.data.storage import read_examples
from pair_aware.data.text import model_input
from pair_aware.paths import CONFIG_DIR, DEVELOPMENT_DIR, EVALUATION_DIR, OFFICIAL_DIR, PROJECT_ROOT
from pair_aware.results.atomic import write_atomic
from pair_aware.schema import load_development, require_split

CORPORA = ("puntuguese", "fakebr", "imdb_cad", "paradetox")
THIRD_STAGE = ("multiblimp_pt", "porsimplessent")
SEEDS = (13, 21, 42, 73, 101)
SELECTION_SEED = 7
LIMIT = 1e-6
GRIDS: dict[str, tuple] = {
    "logistic_regression": (0.1, 1.0, 10.0),
    "decision_tree": (3, 5, 8),
    "random_forest": (5, 10, 20),
}


@dataclass(frozen=True)
class View:
    name: str
    prepare: Callable[[str], str]


def views(lowercase: bool) -> list[View]:
    read = View("read_by_models", lambda text: model_input(text, lowercase))
    return [read, View("original_case", lambda text: model_input(text, False))] if lowercase else [read]


def build(model: str, value: float, seed: int) -> ClassifierMixin:
    if model == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=value, max_iter=5000))
    if model == "decision_tree":
        return DecisionTreeClassifier(max_depth=int(value), min_samples_leaf=5, random_state=seed)
    return RandomForestClassifier(
        n_estimators=300, max_depth=int(value), min_samples_leaf=5, random_state=seed, n_jobs=4
    )


def columns_of(group: str) -> list[str]:
    return list(FEATURES if group == "all" else FEATURE_GROUPS[group])


def select(corpus: str, lowercase: bool, development: Path) -> list[dict]:
    train, validation = load_development(corpus, development)
    rows = []
    for view in views(lowercase):
        fitted, held = (feature_table(frame["text"].map(view.prepare)) for frame in (train, validation))
        for group in ("all", *FEATURE_GROUPS):
            columns = columns_of(group)
            for model, grid in GRIDS.items():
                scored = []
                for value in grid:
                    classifier = build(model, value, SELECTION_SEED).fit(fitted[columns], train["label"])
                    decisions = classifier.predict(held[columns])
                    scored.append((f1_score(validation["label"], decisions, average="macro"), value, classifier))
                score, value, classifier = max(scored, key=lambda item: item[0])
                row = {
                    "corpus": corpus,
                    "view": view.name,
                    "features": group,
                    "model": model,
                    "setting": value,
                    "validation_f1_macro": score,
                }
                if group == "all":
                    importance = permutation_importance(
                        classifier, held, validation["label"], scoring="f1_macro", n_repeats=10, random_state=0
                    )
                    order = np.argsort(-importance.importances_mean)[:5]
                    row["importance"] = {
                        FEATURES[index]: round(float(importance.importances_mean[index]), 4) for index in order
                    }
                rows.append(row)
    return rows


def log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, LIMIT, 1 - LIMIT)
    return np.log(clipped / (1 - clipped))


def evaluate(choice: dict, view: View, frames: dict[str, pd.DataFrame], groups: pd.Series, draws: int) -> list[dict]:
    train, test = frames["train"], frames["test"]
    columns = columns_of(choice["features"])
    fitted, held = (feature_table(frame["text"].map(view.prepare))[columns] for frame in (train, test))
    design = build_design(groups, draws, SEED)
    seeds = SEEDS if choice["model"] != "logistic_regression" else SEEDS[:1]
    measured = []
    for seed in seeds:
        classifier = build(choice["model"], choice["setting"], seed).fit(fitted, train["label"])
        probability = classifier.predict_proba(held)[:, 1]
        predictions = test[["example_id", "pair_id", "label"]].assign(
            score=log_odds(probability), probability=probability
        )
        measured.append(run_metrics(predictions, design, None))
    rows = []
    for metric in measured[0]:
        values = np.stack([item[metric] for item in measured])
        result = estimate(values[:, 0], values[:, 1:].mean(axis=0), design.group_count)
        rows.append(
            {
                **{name: choice[name] for name in ("corpus", "view", "features", "model", "setting")},
                "metric": metric,
                "seeds": len(seeds),
                "mean": result.difference,
                "low_95": result.low_95,
                "high_95": result.high_95,
            }
        )
    return rows


def lowercased(corpora_config: Path) -> dict[str, bool]:
    from pair_aware.experiments.yamlfile import read_yaml

    known = read_yaml(corpora_config)["corpora"]
    return {corpus: bool(known[corpus].get("lowercase_input", False)) for corpus in (*CORPORA, *THIRD_STAGE)}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.surface_controls")
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("--corpus", choices=(*CORPORA, *THIRD_STAGE), action="append")
    parser.add_argument("--development", type=Path, default=DEVELOPMENT_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--selection", type=Path, default=PROJECT_ROOT / "docs" / "selection" / "surface_controls")
    parser.add_argument("--output", type=Path, default=OFFICIAL_DIR / "analysis")
    parser.add_argument("--draws", type=int, default=DRAWS)
    options = parser.parse_args(arguments)
    lowercase = lowercased(CONFIG_DIR / "corpora.yaml")
    results = []
    for corpus in options.corpus or CORPORA:
        path = options.selection / f"{corpus}.json"
        if options.stage == "select":
            rows = select(corpus, lowercase[corpus], options.development)
            write_atomic(path, (json.dumps(rows, indent=2) + "\n").encode())
            print(f"{corpus}: {len(rows)} settings chosen on validation", flush=True)
            continue
        test = read_examples(options.evaluation / corpus / "test.jsonl")
        require_split(test, "test")
        frames = {"train": load_development(corpus, options.development)[0], "test": test}
        groups = read_groups(corpus, options.evaluation, options.output)
        available = {view.name: view for view in views(lowercase[corpus])}
        for choice in json.loads(path.read_text(encoding="utf-8")):
            results += evaluate(choice, available[choice["view"]], frames, groups, options.draws)
        print(f"{corpus}: evaluated", flush=True)
    if options.stage == "evaluate":
        content = pd.DataFrame(results).to_csv(index=False).encode()
        write_atomic(options.output / "surface_controls.csv", content)


if __name__ == "__main__":
    main()

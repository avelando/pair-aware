import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.contrasts import CURVE, FULL, TRANSFORMER, Condition, Contrast, primary, secondary
from pair_aware.analysis.inference import estimate, holm
from pair_aware.analysis.resampling import METRICS, build_design
from pair_aware.analysis.table import (
    Table,
    affected_seeds,
    build_table,
    compare,
    group_runs,
    levels,
    permutation_p,
)
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.loader import load_runs

MARGINS = {"puntuguese": 0.010, "imdb_cad": 0.0056, "paradetox": 0.0018, "fakebr": None}
SUBSETS = {"imdb_contrast_original": ".original", "imdb_contrast_edited": ".contrast"}
OBSERVED_BEFORE = ("puntuguese", "fakebr")
DRAWS = 2000
PERMUTATIONS = 10_000
SEED = 20261230
MAIN_METRIC = "f1_macro"


def evidence(dataset: str, contrast: Contrast, metric: str) -> str:
    neural = all(item.model == TRANSFORMER for item in contrast.conditions)
    reduced = any(item.fraction != FULL for item in contrast.conditions)
    if not neural or (dataset in OBSERVED_BEFORE and not reduced):
        return "specified after observation"
    planned = dataset in MARGINS and contrast.family != "secondary" and metric == MAIN_METRIC
    return "confirmatory" if planned else "secondary"


def read_groups(corpus: str, evaluation: Path, output: Path) -> pd.Series:
    stored = output / "groups" / f"{corpus}.csv"
    if stored.is_file():
        frame = pd.read_csv(stored, dtype=str, keep_default_na=False)
    else:
        with (evaluation / corpus / "test.jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        frame = pd.DataFrame({name: [row[name] for row in rows] for name in ("example_id", "group_id")})
        write_atomic(stored, frame.to_csv(index=False).encode())
    return frame.set_index("example_id")["group_id"]


def contrast_row(table: Table, dataset: str, contrast: Contrast, metric: str, margin: float | None) -> dict | None:
    result = compare(table, contrast, metric, margin)
    if result is None:
        return None
    first, second = levels(table, contrast, metric)
    affected = affected_seeds(table, contrast)
    reduced = compare(table, contrast, metric, margin, affected) if affected else None
    return {
        "dataset": dataset,
        "family": contrast.family,
        "contrast": contrast.name,
        "metric": metric,
        "evidence": evidence(dataset, contrast, metric),
        "first": first,
        "second": second,
        **result.record(),
        "relative_error_change": result.difference / (1 - second) if second < 1 else float("nan"),
        "margin": margin if margin is not None else float("nan"),
        "not_learning_seeds": " ".join(map(str, sorted(affected))),
        "difference_without_them": reduced.difference if reduced else float("nan"),
        "low_95_without_them": reduced.low_95 if reduced else float("nan"),
        "high_95_without_them": reduced.high_95 if reduced else float("nan"),
        "p_value_without_them": reduced.p_value if reduced else float("nan"),
    }


def primary_rows(table: Table, dataset: str, permutations: int) -> list[dict]:
    rows = []
    for contrast in primary():
        row = contrast_row(table, dataset, contrast, MAIN_METRIC, MARGINS[dataset])
        if row is None:
            raise ValueError(f"No result for {dataset}: {contrast.name}")
        rows.append({**row, "p_group_permutation": permutation_p(table, contrast, permutations, SEED)})
    return rows


def secondary_rows(table: Table, dataset: str) -> list[dict]:
    rows = [
        contrast_row(table, dataset, contrast, metric, None)
        for contrast in (*primary(), *secondary())
        for metric in METRICS
        if not (dataset in MARGINS and contrast.family != "secondary" and metric == MAIN_METRIC)
    ]
    return [row for row in rows if row is not None]


def level_rows(table: Table, dataset: str) -> list[dict]:
    rows = []
    for condition, metrics in sorted(table.values.items()):
        for metric, values in metrics.items():
            result = estimate(values[:, 0], values[:, 1:].mean(axis=0), table.design.group_count)
            rows.append(
                {
                    "dataset": dataset,
                    **condition._asdict(),
                    "fraction": "area" if condition.fraction == CURVE else condition.fraction,
                    "metric": metric,
                    "seeds": result.seeds,
                    "mean": result.difference,
                    "sd_over_seeds": float(values[:, 0].std(ddof=1)) if len(values) > 1 else float("nan"),
                    "training_variance": result.training_variance,
                    "evaluation_variance": result.evaluation_variance,
                    "low_95": result.low_95,
                    "high_95": result.high_95,
                }
            )
    return rows


def stability_rows(runs: list, dataset: str, table: Table) -> list[dict]:
    rows = []
    for condition, members in sorted(group_runs(runs).items()):
        decisions = np.stack([run.predictions.set_index("example_id")["score"].sort_index() > 0 for run in members])
        scores = table.values[condition][MAIN_METRIC][:, 0]
        failed = table.not_learning[condition]
        rows.append(
            {
                "dataset": dataset,
                **condition._asdict(),
                "seeds": len(members),
                "f1_macro_min": scores.min(),
                "f1_macro_max": scores.max(),
                "same_decision_in_all_seeds": float((decisions == decisions[0]).all(axis=0).mean()),
                "not_learning_seeds": " ".join(map(str, sorted(failed))),
            }
        )
    return rows


def check_complete(table: Table, dataset: str) -> None:
    needed: set[Condition] = set().union(*(item.conditions for item in (*primary(), *secondary())))
    missing = sorted(needed - table.values.keys())
    if missing:
        raise ValueError(f"{dataset} lacks {len(missing)} conditions, for example {missing[0]}")


def analyse(dataset: str, root: Path, evaluation: Path, output: Path, draws: int, permutations: int) -> dict:
    suffix = SUBSETS.get(dataset)
    corpus = "imdb_contrast" if suffix else dataset
    runs, incomplete = load_runs(root, corpus)
    if incomplete:
        raise ValueError(f"Invalid or incomplete runs: {incomplete[:3]}")
    groups = read_groups(corpus, evaluation, output)
    if suffix:
        groups = groups[groups.index.str.endswith(suffix)]
    table = build_table(runs, build_design(groups, draws, SEED), groups.index if suffix else None)
    check_complete(table, dataset)
    return {
        "primary": primary_rows(table, dataset, permutations) if dataset in MARGINS else [],
        "secondary": secondary_rows(table, dataset),
        "levels": level_rows(table, dataset),
        "stability": [] if suffix else stability_rows(runs, dataset, table),
    }


def correct_families(frame: pd.DataFrame) -> pd.DataFrame:
    corrected = frame.copy()
    for source, target in (("p_value", "p_holm"), ("p_equivalence", "p_equivalence_holm")):
        corrected[target] = corrected.groupby("family")[source].transform(lambda values: holm(values.to_numpy()))
    different, equivalent = corrected["p_holm"] < 0.05, corrected["p_equivalence_holm"] < 0.05
    corrected["outcome"] = np.select(
        [different & equivalent, different, equivalent],
        ["difference within the margin", "difference", "equivalent"],
        "inconclusive",
    )
    return corrected.sort_values(["family", "contrast", "dataset"]).reset_index(drop=True)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.compare")
    parser.add_argument("--root", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--output", type=Path, default=OFFICIAL_DIR / "analysis")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    datasets = [*MARGINS, "imdb_contrast", *SUBSETS]
    work = partial(
        analyse,
        root=options.root,
        evaluation=options.evaluation,
        output=options.output,
        draws=options.draws,
        permutations=options.permutations,
    )
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(work, datasets))
    for name in ("primary", "secondary", "levels", "stability"):
        frame = pd.DataFrame([row for part in parts for row in part[name]])
        if name == "primary":
            frame = correct_families(frame)
        write_atomic(options.output / f"{name}.csv", frame.to_csv(index=False, na_rep="n/a").encode())
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()

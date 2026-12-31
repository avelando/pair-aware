import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.compare import DRAWS, MAIN_METRIC, SEED, contrast_row, read_groups
from pair_aware.analysis.contrasts import FULL, Condition, neural, primary, secondary
from pair_aware.analysis.errors import (
    agreement_rows,
    describe_condition,
    outcome_counts,
    pair_frame,
    sample_cases,
    stratum_rows,
    usual_success,
)
from pair_aware.analysis.inference import estimate
from pair_aware.analysis.resampling import Design, build_design, run_metrics
from pair_aware.analysis.table import build_table, group_runs
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.loader import Run, load_runs

DATASETS = ("puntuguese", "fakebr", "imdb_cad", "paradetox", "imdb_contrast")
EXTERNAL, REFERENCE, EDITED = "imdb_contrast", "imdb_cad", ".contrast"
STRATA = ("recurring_edits", "shared_opening", "same_tfidf")
READING = (
    (neural("real", "ce"), neural("individual", "ce")),
    (neural("real", "margin"), neural("random", "margin")),
)
CASES_PER_CELL = 3
CHANGE_METRICS = ("f1_macro", "mcc", "accuracy", "roc_auc")
TABLES = ("outcomes", "agreement", "strata", "cases", "sensitivity", "change")


def comparisons() -> list[tuple[Condition, Condition]]:
    chosen = dict.fromkeys(pair for item in primary() for pair in (*item.plus, *item.minus))
    linear = [pair for item in secondary() for pair in item.plus if pair[1].loss == "none"]
    chosen.update(dict.fromkeys(pair for pair in linear if pair[0].fraction == FULL))
    return list(chosen)


def read_pairs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"pair_id": str}, keep_default_na=False).set_index("pair_id")


def load_grouped(root: Path, corpus: str) -> dict[Condition, list[Run]]:
    runs, incomplete = load_runs(root, corpus)
    if incomplete:
        raise ValueError(f"Invalid or incomplete runs: {incomplete[:3]}")
    return group_runs(runs)


def bands_of(pairs: pd.DataFrame) -> pd.DataFrame:
    banded = pairs.filter(regex="_band$").rename(columns=lambda name: name.removesuffix("_band"))
    varied = [name for name in STRATA if pairs[name].nunique() > 1]
    return banded.join(pairs[varied])


def case_rows(runs: dict[Condition, list[Run]], bands: pd.DataFrame, dataset: str) -> list[dict]:
    rows = []
    for first, second in READING:
        chosen = sample_cases(
            usual_success(runs[first]), usual_success(runs[second]), bands["cosine"], CASES_PER_CELL, SEED
        )
        sides = {**describe_condition("first_", first), **describe_condition("second_", second)}
        rows += [{"dataset": dataset, **sides, **row} for row in chosen.to_dict("records")]
    return rows


def sensitivity_rows(
    runs: dict[Condition, list[Run]], pairs: pd.DataFrame, groups: pd.Series, dataset: str, draws: int
) -> list[dict]:
    rows = []
    for name in ("shared_opening", "same_tfidf"):
        affected = pairs[pairs[name] == "yes"]
        if affected.empty or len(affected) == len(pairs):
            continue
        kept = groups.drop([*affected["positive_id"], *affected["negative_id"]])
        members = [run for found in runs.values() for run in found]
        table = build_table(members, build_design(kept, draws, SEED), kept.index)
        for contrast in primary():
            row = contrast_row(table, dataset, contrast, MAIN_METRIC, None)
            if row is not None:
                rows.append({"without": name, "removed_pairs": len(affected), **row})
    return rows


def joint_designs(
    reference: pd.Series, external: pd.Series, links: dict[str, str], draws: int
) -> tuple[Design, Design]:
    renamed = external.map(lambda name: links.get(name) or name)
    joint = build_design(pd.concat([reference, renamed]), draws, SEED)
    size = len(reference)
    return (
        Design(joint.example_ids[:size], joint.groups[:size], joint.weights),
        Design(joint.example_ids[size:], joint.groups[size:], joint.weights),
    )


def change_rows(
    reference: dict[Condition, list[Run]], external: dict[Condition, list[Run]], designs: tuple[Design, Design]
) -> list[dict]:
    rows = []
    for condition in sorted(reference.keys() & external.keys()):
        seeds = [[run.identity["seed"] for run in side[condition]] for side in (reference, external)]
        if seeds[0] != seeds[1]:
            raise ValueError(f"Different seeds for {condition}")
        measured = [
            [
                run_metrics(run.predictions[run.predictions["example_id"].isin(design.example_ids)], design, None)
                for run in side[condition]
            ]
            for side, design in zip((reference, external), designs)
        ]
        for metric in CHANGE_METRICS:
            before, after = (np.stack([item[metric] for item in side]) for side in measured)
            absolute = after - before
            relative = np.divide(absolute, before, out=np.zeros_like(absolute), where=before != 0)
            row = {"dataset": EXTERNAL, **condition._asdict(), "metric": metric}
            row |= {"reference": before[:, 0].mean(), "edited": after[:, 0].mean()}
            for name, values in (("change", absolute), ("relative_change", relative)):
                result = estimate(values[:, 0], values[:, 1:].mean(axis=0), designs[0].group_count)
                row |= {name: result.difference, f"{name}_low_95": result.low_95, f"{name}_high_95": result.high_95}
            rows.append(row)
    return rows


def analyse(dataset: str, root: Path, evaluation: Path, output: Path, draws: int) -> dict[str, list[dict]]:
    runs = load_grouped(root, dataset)
    pairs = read_pairs(output / "pairs" / f"{dataset}.csv")
    groups, bands = read_groups(dataset, evaluation, output), bands_of(pairs)
    design = build_design(groups, draws, SEED)
    codes = pd.Series(design.groups, index=design.example_ids)
    pair_groups = pairs["positive_id"].map(codes)
    found: dict[str, list[dict]] = {name: [] for name in TABLES}
    found["outcomes"] = [
        {
            "dataset": dataset,
            **condition._asdict(),
            "seed": run.identity["seed"],
            **outcome_counts(pair_frame(run.predictions)),
        }
        for condition, members in sorted(runs.items())
        for run in members
    ]
    full = {condition: members for condition, members in runs.items() if condition.fraction == FULL}
    found["agreement"] = agreement_rows(runs, comparisons(), dataset)
    found["strata"] = stratum_rows(full, bands, pair_groups, design, dataset)
    found["cases"] = case_rows(runs, bands, dataset)
    if dataset != EXTERNAL:
        found["sensitivity"] = sensitivity_rows(runs, pairs, groups, dataset, draws)
        return found
    links = pairs.drop_duplicates("group_id").set_index("group_id")["reference_group"].to_dict()
    edited = groups[groups.index.str.endswith(EDITED)]
    designs = joint_designs(read_groups(REFERENCE, evaluation, output), edited, links, draws)
    found["change"] = change_rows(load_grouped(root, REFERENCE), runs, designs)
    return found


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.describe_errors")
    parser.add_argument("--root", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--output", type=Path, default=OFFICIAL_DIR / "analysis")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    work = partial(
        analyse, root=options.root, evaluation=options.evaluation, output=options.output, draws=options.draws
    )
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(work, DATASETS))
    for name in TABLES:
        frame = pd.DataFrame([row for part in parts for row in part[name]])
        write_atomic(options.output / f"{name}.csv", frame.to_csv(index=False, na_rep="n/a").encode())
        print(f"{name}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

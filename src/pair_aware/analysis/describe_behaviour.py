import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from pair_aware.analysis.behaviour import (
    DIFFICULTY,
    Bands,
    band_rows,
    change_row,
    contrast_rows,
    correct_texts,
    difficulty,
    level_rows,
    measure,
    partner_slope,
)
from pair_aware.analysis.compare import DRAWS, SEED, read_groups
from pair_aware.analysis.contrasts import FULL, LOSSES, PAIRED, TRANSFORMER, Condition, Contrast, neural, primary
from pair_aware.analysis.describe_errors import read_pairs
from pair_aware.analysis.errors import describe_condition
from pair_aware.analysis.inference import estimate
from pair_aware.analysis.pair_values import BANDS
from pair_aware.analysis.resampling import build_design
from pair_aware.analysis.table import build_table, group_runs
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.loader import Run, load_runs

DATASETS = ("puntuguese", "fakebr", "imdb_cad", "paradetox", "imdb_contrast")
MORE_SEEDS, PORTUGUESE = "s3_more_seeds", "p1_portuguese_pairs"
PORTUGUESE_DATASETS = ("multiblimp_pt", "porsimplessent", "museum_pt")
PORTUGUESE_LOSSES = ("ce", "margin", "contrastive")
MEASURES = ("cosine", "edited_share", "length_difference")
REFERENCE = neural("balanced", "ce")
SLOPE_STEP = 0.1
SLOPES = {
    "artificial partners": ("dissimilarity", "random", "similarity"),
    "all partners": ("dissimilarity", "random", "similarity", "real"),
}
TABLES = ("outcomes", "consistency", "bands", "changes", "partners")
CHANGES = (
    (neural("individual", "ce"), neural("balanced", "ce")),
    (neural("individual", "ce"), neural("random", "ce")),
    (neural("individual", "ce"), neural("real", "ce")),
    (neural("random", "ce"), neural("real", "ce")),
    (neural("random", "margin"), neural("real", "margin")),
    (neural("random", "contrastive"), neural("real", "contrastive")),
    (neural("real", "ce"), neural("real", "margin")),
    (neural("real", "ce"), neural("real", "contrastive")),
)


def band_contrasts(losses: tuple[str, ...]) -> list[Contrast]:
    chosen = {
        "paired - individual, ce": [(neural(name, "ce"), neural("individual", "ce")) for name in PAIRED],
        "real - random, all losses": [(neural("real", loss), neural("random", loss)) for loss in losses],
        "margin - ce, paired": [(neural(name, "margin"), neural(name, "ce")) for name in PAIRED],
        "contrastive - ce, paired": [(neural(name, "contrastive"), neural(name, "ce")) for name in PAIRED],
    }
    return [Contrast("bands", name, tuple(pairs)) for name, pairs in chosen.items()]


def complete(roots: list[Path], dataset: str) -> dict[Condition, list[Run]]:
    runs = []
    for root in roots:
        found, incomplete = load_runs(root, dataset)
        if incomplete or not found:
            raise ValueError(f"Missing or incomplete runs of {dataset} in {root}")
        runs += found
    chosen = [run for run in runs if run.config["baseline"] is None and run.config["nominal_fraction"] == 1]
    return group_runs([run for run in chosen if "updates" not in run.config["settings"]])


def partner_rows(runs: dict[Condition, list[Run]], groups: pd.Series, similarity: pd.Series, draws: int) -> list[dict]:
    rows = []
    for name, strategies in SLOPES.items():
        for loss in ("ce", "contrastive"):
            conditions = [Condition(TRANSFORMER, strategy, loss, FULL) for strategy in strategies]
            if any(condition not in runs for condition in conditions):
                continue
            seeds = set.intersection(*({run.identity["seed"] for run in runs[item]} for item in conditions))
            members = [run for item in conditions for run in runs[item] if run.identity["seed"] in seeds]
            table = build_table(members, build_design(groups, draws, SEED))
            for metric in ("f1_macro", "pair_exact_match"):
                scores = [table.values[item][metric] for item in conditions]
                slopes = SLOPE_STEP * partner_slope(scores, [similarity[item.strategy] for item in conditions])
                result = estimate(slopes[:, 0], slopes[:, 1:].mean(axis=0), table.design.group_count)
                rows.append(
                    {
                        "partners": name,
                        "loss": loss,
                        "metric": metric,
                        "lowest_similarity": min(similarity[item] for item in strategies),
                        "highest_similarity": max(similarity[item] for item in strategies),
                        **{f"mean_{item.strategy}": table.values[item][metric][:, 0].mean() for item in conditions},
                        "change_per_0.1": result.difference,
                        "low_95": result.low_95,
                        "high_95": result.high_95,
                        "p_value": result.p_value,
                        "seeds": result.seeds,
                    }
                )
    return rows


def analyse(
    dataset: str,
    roots: list[Path],
    described: Path,
    stored: Path,
    evaluation: Path,
    draws: int,
    losses: tuple[str, ...] = LOSSES,
) -> dict:
    runs = complete(roots, dataset)
    pairs = read_pairs(described / f"{dataset}.csv").sort_index()
    groups = read_groups(dataset, evaluation, stored)
    design = build_design(groups, draws, SEED)
    codes = pairs["positive_id"].map(pd.Series(design.groups, index=design.example_ids)).to_numpy()
    most = max(len(members) for members in runs.values())
    repeated = {condition: members for condition, members in runs.items() if len(members) == most}
    measured = measure(repeated, pairs.index)
    contrasts = [
        item
        for item in primary(losses)
        if item.family != "H5" and all(condition in measured for condition in item.conditions)
    ]
    bands: Bands = {name: (pairs[f"{name}_band"].to_numpy(), BANDS) for name in MEASURES}
    bands["difficulty"] = difficulty(measured[REFERENCE]["exact"]), DIFFICULTY
    found = {
        "outcomes": level_rows(measured, codes, design),
        "consistency": contrast_rows(measured, contrasts, codes, design),
        "bands": band_rows(measured, band_contrasts(losses), bands, codes, design),
        "changes": [
            {
                **describe_condition("first_", first),
                **describe_condition("second_", second),
                **change_row(correct_texts(repeated[first]), correct_texts(repeated[second])),
            }
            for first, second in CHANGES
        ],
        "partners": [],
    }
    summary = pd.read_csv(described / "summary.csv")
    chosen = summary.query("dataset == @dataset and split == 'train' and measure == 'cosine'")
    if len(chosen):
        found["partners"] = partner_rows(runs, groups, chosen.set_index("strategy")["mean"], draws)
    return {name: [{"dataset": dataset, **row, "evidence": "exploratory"} for row in found[name]] for name in TABLES}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.describe_behaviour")
    parser.add_argument("--study", choices=("official", PORTUGUESE), default="official")
    parser.add_argument("--official", type=Path, default=OFFICIAL_DIR)
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    analysis = options.supplementary / "analysis"
    datasets: tuple[str, ...] = DATASETS
    losses: tuple[str, ...] = LOSSES
    if options.study == PORTUGUESE:
        datasets, losses = PORTUGUESE_DATASETS, PORTUGUESE_LOSSES
        roots, described = [options.supplementary / PORTUGUESE / "runs"], analysis / "portuguese" / "pairs"
        output = analysis / "portuguese" / "behaviour"
    else:
        roots = [options.official / "runs", options.supplementary / MORE_SEEDS / "runs"]
        described, output = options.official / "analysis" / "pairs", analysis / "behaviour"
    work = partial(
        analyse,
        roots=roots,
        described=described,
        stored=analysis,
        evaluation=options.evaluation,
        draws=options.draws,
        losses=losses,
    )
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(work, datasets))
    for name in TABLES:
        frame = pd.DataFrame([row for part in parts for row in part[name]])
        write_atomic(output / f"{name}.csv", frame.to_csv(index=False, na_rep="n/a").encode())
        print(f"{name}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

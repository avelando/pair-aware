import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.compare import DRAWS, MARGINS, SEED, read_groups
from pair_aware.analysis.contrasts import FULL, LINEAR, PAIRED, REDUCED
from pair_aware.analysis.inference import estimate, holm
from pair_aware.analysis.resampling import Design, build_design, ratio, run_metrics
from pair_aware.analysis.table import condition_of
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.layout import FITTED
from pair_aware.results.loader import Run, load_runs

BINS = 10
MEASURES = ("f1_macro", "fitted_f1_macro", "roc_auc", "pair_exact_match", "brier_score", "calibration_error")
LOWER_IS_BETTER = ("brier_score", "calibration_error")
type Values = dict[tuple[str, str], dict[str, np.ndarray]]


def probability_metrics(predictions: pd.DataFrame, design: Design) -> dict[str, np.ndarray]:
    aligned = predictions.set_index("example_id").loc[design.example_ids]
    labels, probability = (aligned[name].to_numpy(dtype=float) for name in ("label", "probability"))
    totals = design.weights @ np.bincount(design.groups, minlength=design.group_count)
    squares = np.bincount(design.groups, weights=(probability - labels) ** 2, minlength=design.group_count)
    bins = np.minimum((probability * BINS).astype(int), BINS - 1)
    gaps = np.zeros((design.group_count, BINS))
    np.add.at(gaps, (design.groups, bins), probability - labels)
    return {
        "brier_score": ratio(design.weights @ squares, totals),
        "calibration_error": ratio(np.abs(design.weights @ gaps).sum(axis=1), totals),
    }


def measured(run: Run, design: Design) -> dict[str, np.ndarray]:
    threshold = run.metrics.get(FITTED, {}).get("threshold")
    return run_metrics(run.predictions, design, threshold) | probability_metrics(run.predictions, design)


def collect(runs: list[Run], design: Design, fraction: int) -> Values:
    found: dict[tuple[str, str], list[dict]] = {}
    for run in sorted(runs, key=lambda item: item.identity["seed"]):
        condition = condition_of(run)
        if condition.fraction == fraction and condition.model in {*LINEAR, *LINEAR.values()}:
            found.setdefault((condition.model, condition.strategy), []).append(measured(run, design))
    return {key: {name: np.stack([item[name] for item in items]) for name in MEASURES} for key, items in found.items()}


def sides(model: str) -> list[tuple[str, str, tuple[str, str], tuple[str, str]]]:
    relational = LINEAR[model]
    return [
        *(("method", f"{name} - individual", (relational, name), (model, "individual")) for name in PAIRED),
        *(("partner", f"real - {name}", (relational, "real"), (relational, name)) for name in PAIRED if name != "real"),
    ]


def rows_of(values: Values, design: Design, dataset: str, fraction: int) -> list[dict]:
    rows = []
    for model in LINEAR:
        for question, name, first, second in sides(model):
            for metric in MEASURES:
                left, right = values[first][metric], values[second][metric]
                size = max(len(left), len(right))
                difference = np.broadcast_to(left, (size, left.shape[1])) - right
                result = estimate(difference[:, 0], difference[:, 1:].mean(axis=0), design.group_count)
                rows.append(
                    {
                        "dataset": dataset,
                        "fraction": fraction,
                        "question": question,
                        "model": model.removeprefix("tfidf_"),
                        "contrast": name,
                        "metric": metric,
                        "first": float(left[:, 0].mean()),
                        "second": float(right[:, 0].mean()),
                        **{
                            key: result.record()[key] for key in ("difference", "low_95", "high_95", "p_value", "seeds")
                        },
                    }
                )
    return rows


def analyse(dataset: str, root: Path, evaluation: Path, stored: Path, draws: int) -> list[dict]:
    runs, incomplete = load_runs(root, dataset)
    if incomplete or not runs:
        raise ValueError(f"Missing or incomplete runs of {dataset}")
    design = build_design(read_groups(dataset, evaluation, stored), draws, SEED)
    return [
        row
        for fraction in (*REDUCED, FULL)
        for row in rows_of(collect(runs, design, fraction), design, dataset, fraction)
    ]


def correct(frame: pd.DataFrame) -> pd.DataFrame:
    full = frame["fraction"] == FULL
    corrected = frame.assign(p_holm=np.nan, evidence="retrospective")
    grouped = frame[full].groupby(["question", "metric"])["p_value"]
    corrected.loc[full, "p_holm"] = grouped.transform(lambda values: holm(values.to_numpy()))
    better = np.where(frame["metric"].isin(LOWER_IS_BETTER), -frame["difference"], frame["difference"])
    decided = corrected["p_holm"] < 0.05
    corrected["outcome"] = np.select(
        [~full, decided & (better < 0), decided & (better > 0)], ["not tested", "worse", "better"], "inconclusive"
    )
    return corrected


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.linear_review")
    parser.add_argument("--root", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--analysis", type=Path, default=OFFICIAL_DIR / "analysis")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    work = partial(
        analyse, root=options.root, evaluation=options.evaluation, stored=options.analysis, draws=options.draws
    )
    with ProcessPoolExecutor(options.workers) as pool:
        rows = [row for part in pool.map(work, MARGINS) for row in part]
    frame = correct(pd.DataFrame(rows))
    write_atomic(options.analysis / "linear_review.csv", frame.to_csv(index=False, na_rep="n/a").encode())
    print(f"linear review: {len(frame)} rows")


if __name__ == "__main__":
    main()

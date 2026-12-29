import argparse
from pathlib import Path

import pandas as pd

from pair_aware.paths import OFFICIAL_DIR
from pair_aware.results.aggregate import (
    confusion_mean,
    confusion_per_run,
    costs,
    native_margins,
    per_run_table,
    summary_table,
)
from pair_aware.results.atomic import write_atomic
from pair_aware.results.layout import FITTED
from pair_aware.results.loader import load_runs
from pair_aware.results.tables import NOT_APPLICABLE, comparison_table, markdown_table

COMPARISONS = {
    "strategy": (["model", "loss", "configuration"], "strategy"),
    "loss": (["model", "strategy", "configuration"], "loss"),
    "fraction": (["model", "strategy", "loss", "variant"], "nominal_fraction"),
    "linear": (["family", "configuration"], "relational"),
}
LINEAR = {"tfidf_logreg", "pairwise_logreg", "tfidf_linear_svm", "pairwise_linear_svm"}


def write_csv(table: pd.DataFrame, path: Path) -> None:
    write_atomic(path, table.to_csv(index=False, na_rep=NOT_APPLICABLE).encode())


def write_comparison(summary: pd.DataFrame, output: Path, stem: str, prefix: str) -> None:
    table = comparison_table(summary, prefix)
    write_csv(table, output / f"{stem}.csv")
    write_atomic(output / f"{stem}.md", markdown_table(table).encode())


def comparison_rows(rows: pd.DataFrame, axis: str) -> pd.DataFrame:
    held_fixed, varied = COMPARISONS[axis]
    comparing = rows
    if axis == "linear":
        comparing = rows[rows["baseline"].isin(LINEAR)].copy()
        comparing["family"] = comparing["baseline"].str.replace(r"^(tfidf_|pairwise_)", "", regex=True)
        comparing["relational"] = comparing["baseline"].str.startswith("pairwise_")
    elif axis == "fraction":
        comparing = rows.assign(variant=rows["configuration"].str.partition("-")[2])
    counts = comparing.groupby(held_fixed, dropna=False)[varied].transform("nunique")
    return comparing[counts > 1].sort_values([*held_fixed, varied])


def write_comparisons(summary: pd.DataFrame, output: Path) -> None:
    for (corpus, language), rows in summary.groupby(["corpus", "language"]):
        for axis in COMPARISONS:
            comparing = comparison_rows(rows, axis)
            stem = f"comparison_{axis}_{corpus}_{language}"
            write_comparison(comparing, output, stem, "")
            fitted = f"{FITTED}_f1_macro_mean"
            if fitted in comparing.columns:
                write_comparison(comparing[comparing[fitted].notna()], output, f"{stem}_{FITTED}", f"{FITTED}_")


def summarize(root: Path, output: Path) -> dict:
    runs, incomplete = load_runs(root)
    if not runs:
        raise ValueError(f"No completed runs under {root}")
    summary = summary_table(runs)
    confusion = confusion_per_run(runs)
    fit_costs, inference_costs = costs(runs)
    tables = {
        "runs": per_run_table(runs),
        "summary": summary,
        "confusion_per_run": confusion,
        "confusion_mean": confusion_mean(confusion),
        "fit_costs": fit_costs,
        "inference_costs": inference_costs,
        "native_score_margins": native_margins(runs),
    }
    for name, table in tables.items():
        write_csv(table, output / f"{name}.csv")
    write_comparisons(summary, output)
    return {"n_runs": len(runs), "incomplete": [str(path) for path in incomplete]}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.results.summarize")
    parser.add_argument("--root", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--output", type=Path, default=OFFICIAL_DIR / "summary")
    options = parser.parse_args(arguments)
    report = summarize(options.root, options.output)
    print(f"Summarized {report['n_runs']} completed runs")
    for path in report["incomplete"]:
        print(f"Incomplete run ignored: {path}")


if __name__ == "__main__":
    main()

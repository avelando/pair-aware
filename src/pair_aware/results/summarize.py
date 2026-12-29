import argparse
from pathlib import Path

import pandas as pd

from pair_aware.results.aggregate import confusion_mean, confusion_per_run, per_run_table, summary_table
from pair_aware.results.layout import FITTED
from pair_aware.results.loader import load_runs
from pair_aware.results.tables import NOT_APPLICABLE, comparison_table, markdown_table


def write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, na_rep=NOT_APPLICABLE)


def write_comparison(summary: pd.DataFrame, output: Path, stem: str, prefix: str) -> None:
    table = comparison_table(summary, prefix)
    write_csv(table, output / f"{stem}.csv")
    (output / f"{stem}.md").write_text(markdown_table(table), encoding="utf-8")


def write_comparisons(summary: pd.DataFrame, output: Path) -> None:
    for (corpus, language), rows in summary.groupby(["corpus", "language"]):
        stem = f"comparison_{corpus}_{language}"
        write_comparison(rows, output, stem, "")
        fitted = f"{FITTED}_f1_macro_mean"
        if fitted in rows.columns and rows[fitted].notna().any():
            write_comparison(rows[rows[fitted].notna()], output, f"{stem}_{FITTED}", f"{FITTED}_")


def summarize(root: Path, output: Path) -> dict:
    runs, incomplete = load_runs(root)
    if not runs:
        raise ValueError(f"No completed runs under {root}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summary_table(runs)
    per_run = confusion_per_run(runs)
    write_csv(per_run_table(runs), output / "runs.csv")
    write_csv(summary, output / "summary.csv")
    write_csv(per_run, output / "confusion_per_run.csv")
    write_csv(confusion_mean(per_run), output / "confusion_mean.csv")
    write_comparisons(summary, output)
    return {"n_runs": len(runs), "incomplete": [str(path) for path in incomplete]}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.results.summarize")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(arguments)
    report = summarize(options.root, options.output)
    print(f"Summarized {report['n_runs']} completed runs")
    for path in report["incomplete"]:
        print(f"Incomplete run ignored: {path}")


if __name__ == "__main__":
    main()

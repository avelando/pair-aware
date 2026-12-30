import pandas as pd

from pair_aware.results.layout import CONDITION_FIELDS, FITTED

COMPARED_METRICS = (
    "f1_macro",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "balanced_accuracy",
    "mcc",
    "roc_auc",
    "pairwise_accuracy",
    "pair_exact_match",
    "probability_margin_mean",
)
ROW_FIELDS = (*CONDITION_FIELDS[2:], "nominal_fraction", "baseline", "n", "deterministic", "single_class_runs")
NOT_APPLICABLE = "n/a"


def comparison_table(summary: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = list(ROW_FIELDS)
    for name in COMPARED_METRICS:
        if f"{prefix}{name}_mean" in summary.columns:
            columns += [f"{prefix}{name}_mean", f"{prefix}{name}_std"]
    return summary[columns].reset_index(drop=True)


def format_cell(mean: float, std: float) -> str:
    if pd.isna(mean):
        return NOT_APPLICABLE
    spread = NOT_APPLICABLE if pd.isna(std) else f"{std:.4f}"
    return f"{mean:.4f} ± {spread}"


def markdown_table(table: pd.DataFrame) -> str:
    metrics = [name.removesuffix("_mean") for name in table.columns if name.endswith("_mean")]
    header = [*ROW_FIELDS, *(name.removeprefix(f"{FITTED}_") for name in metrics)]
    lines = [header, ["---"] * len(header)]
    for row in table.to_dict("records"):
        cells = [str(row[name]) for name in ROW_FIELDS]
        cells += [format_cell(row[f"{name}_mean"], row[f"{name}_std"]) for name in metrics]
        lines.append(cells)
    return "".join("| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |\n" for line in lines)

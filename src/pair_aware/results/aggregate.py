import numpy as np
import pandas as pd

from pair_aware.results.integrity import SUBSETS
from pair_aware.results.layout import CONDITION_FIELDS, FITTED, IDENTITY_FIELDS
from pair_aware.results.loader import Run

CONFUSION = ("tn", "fp", "fn", "tp")


def flat_metrics(metrics: dict, prefix: str = "") -> dict:
    result = {}
    for name, value in metrics.items():
        if name == SUBSETS:
            for subset, rows in value.items():
                result.update(flat_metrics(rows, f"{prefix}{subset}_"))
        elif name == FITTED:
            result.update(flat_metrics(value, f"{prefix}{FITTED}_"))
        elif not name.startswith("score_margin_"):
            result[f"{prefix}{name}"] = value
    return result


def model_family(run: Run) -> str:
    baseline = run.config.get("baseline")
    return baseline.removeprefix("pairwise_").removeprefix("tfidf_") if baseline else "transformer"


def run_fields(run: Run) -> dict:
    return {
        **run.identity,
        "fit_id": run.config.get("fit_id"),
        "trained_on": run.config.get("trained_on", run.identity["corpus"]),
        "baseline": run.config.get("baseline"),
        "nominal_fraction": run.config.get("nominal_fraction"),
        "deterministic": run.config.get("deterministic", False),
    }


def per_run_table(runs: list[Run]) -> pd.DataFrame:
    rows = [
        {**run_fields(run), "effective_fraction": run.config.get("effective_fraction"), **flat_metrics(run.metrics)}
        for run in runs
    ]
    return pd.DataFrame(rows).sort_values(list(IDENTITY_FIELDS)).reset_index(drop=True)


def group_by_condition(runs: list[Run]) -> dict[tuple, list[Run]]:
    groups: dict[tuple, list[Run]] = {}
    for run in runs:
        groups.setdefault(tuple(str(run.identity[name]) for name in CONDITION_FIELDS), []).append(run)
    return dict(sorted(groups.items()))


def predicts_single_class(run: Run) -> bool:
    positive, negative = run.metrics["tp"] + run.metrics["fp"], run.metrics["tn"] + run.metrics["fn"]
    return not (positive and negative)


def condition_summary(runs: list[Run]) -> dict:
    table = pd.DataFrame([flat_metrics(run.metrics) for run in runs])
    deterministic = all(run.config.get("deterministic", False) for run in runs)
    summary: dict = {
        "n": len(runs),
        "deterministic": deterministic,
        "single_class_runs": sum(predicts_single_class(run) for run in runs),
    }
    for name in table.columns:
        values = table[name].dropna().astype(float)
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_std"] = float(values.std(ddof=1)) if not deterministic and len(values) > 1 else np.nan
    return summary


def summary_table(runs: list[Run]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                **{key: value for key, value in run_fields(members[0]).items() if key not in ("seed", "fit_id")},
                **condition_summary(members),
            }
            for members in group_by_condition(runs).values()
        ]
    )


def native_margins(runs: list[Run]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_family": model_family(run),
                **run_fields(run),
                **{name: value for name, value in run.metrics.items() if name.startswith("score_margin_")},
            }
            for run in runs
        ]
    ).sort_values(["model_family", *IDENTITY_FIELDS])


def costs(runs: list[Run]) -> tuple[pd.DataFrame, pd.DataFrame]:
    fits, inference = [], []
    for run in runs:
        fields = run_fields(run)
        runtime = {name: value for name, value in run.runtime.items() if isinstance(value, (int, float, str))}
        if run.config.get("trained_on") is None:
            fits.append({**fields, **runtime, "effective_fraction": run.config.get("effective_fraction")})
        key = run.identity["corpus"] if run.config.get("evaluation_split") == "test" else "validation"
        inference.append({**fields, "inference_seconds": run.runtime.get("inference_seconds", {}).get(key)})
        if key != "validation" and run.config.get("trained_on") is None:
            inference.append(
                {
                    **fields,
                    "evaluation_split": "validation",
                    "inference_seconds": run.runtime.get("inference_seconds", {}).get("validation"),
                }
            )
    return pd.DataFrame(fits), pd.DataFrame(inference)


def confusion_rows(run: Run) -> list[dict]:
    rows = [{**run.identity, "threshold_rule": "zero", **{name: run.metrics[name] for name in CONFUSION}}]
    if FITTED in run.metrics:
        fitted = run.metrics[FITTED]
        rows.append({**run.identity, "threshold_rule": FITTED, **{name: fitted[name] for name in CONFUSION}})
    return rows


def confusion_per_run(runs: list[Run]) -> pd.DataFrame:
    table = pd.DataFrame([row for run in runs for row in confusion_rows(run)])
    return table.sort_values(["threshold_rule", *IDENTITY_FIELDS]).reset_index(drop=True)


def confusion_mean(per_run: pd.DataFrame) -> pd.DataFrame:
    grouped = per_run.groupby(["threshold_rule", *CONDITION_FIELDS])
    means = grouped[list(CONFUSION)].mean()
    means.insert(0, "n", grouped.size())
    return means.reset_index()

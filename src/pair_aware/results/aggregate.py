import numpy as np
import pandas as pd

from pair_aware.results.layout import CONDITION_FIELDS, FITTED, IDENTITY_FIELDS
from pair_aware.results.loader import Run

CONFUSION = ("tn", "fp", "fn", "tp")


def flat_metrics(metrics: dict) -> dict:
    main = {name: value for name, value in metrics.items() if name != FITTED}
    fitted = {f"{FITTED}_{name}": value for name, value in metrics.get(FITTED, {}).items()}
    return {**main, **fitted}


def per_run_table(runs: list[Run]) -> pd.DataFrame:
    rows = [{**run.identity, **flat_metrics(run.metrics)} for run in runs]
    table = pd.DataFrame(rows)
    return table.sort_values(list(IDENTITY_FIELDS)).reset_index(drop=True)


def group_by_condition(runs: list[Run]) -> dict[tuple, list[Run]]:
    groups: dict[tuple, list[Run]] = {}
    for run in runs:
        groups.setdefault(tuple(str(run.identity[name]) for name in CONDITION_FIELDS), []).append(run)
    return dict(sorted(groups.items()))


def sorted_scores(run: Run) -> np.ndarray:
    return run.predictions.sort_values("example_id")["score"].to_numpy(dtype=float)


def identical_scores(runs: list[Run]) -> bool:
    reference = sorted_scores(runs[0])
    return all(
        len(sorted_scores(run)) == len(reference) and np.allclose(sorted_scores(run), reference, rtol=0, atol=1e-9)
        for run in runs[1:]
    )


def is_deterministic(runs: list[Run]) -> bool:
    declared = all(run.config.get("seed_dependent", True) is False for run in runs)
    return declared and identical_scores(runs) and all(run.metrics == runs[0].metrics for run in runs[1:])


def condition_summary(runs: list[Run]) -> dict:
    table = pd.DataFrame([flat_metrics(run.metrics) for run in runs])
    deterministic = is_deterministic(runs)
    summary = {"n": len(runs), "deterministic": deterministic}
    for name in table.columns:
        values = table[name].dropna().astype(float)
        applicable = not deterministic and len(values) > 1
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_std"] = float(values.std(ddof=1)) if applicable else np.nan
    return summary


def summary_table(runs: list[Run]) -> pd.DataFrame:
    rows = [
        {**dict(zip(CONDITION_FIELDS, condition)), **condition_summary(members)}
        for condition, members in group_by_condition(runs).items()
    ]
    return pd.DataFrame(rows)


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

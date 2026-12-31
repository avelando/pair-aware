import numpy as np
import pandas as pd

from pair_aware.analysis.contrasts import Condition
from pair_aware.analysis.inference import estimate
from pair_aware.analysis.resampling import Design, ratio
from pair_aware.results.loader import Run
from pair_aware.schema import NEGATIVE, POSITIVE

UNITS = ("text", "pair exact", "pair ordered")
SAMPLED_PATTERNS = ("both", "only first", "only second", "neither")
MAJORITY = 0.5
MINIMUM_GROUPS = 10


def pair_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    sides = {
        name: predictions[predictions["label"] == label].set_index("pair_id")["score"].sort_index()
        for name, label in (("positive", POSITIVE), ("negative", NEGATIVE))
    }
    if not sides["positive"].index.equals(sides["negative"].index) or not sides["positive"].index.is_unique:
        raise ValueError("Expected complete pairs")
    frame = pd.DataFrame(sides)
    frame["positive_correct"] = frame["positive"] > 0
    frame["negative_correct"] = ~(frame["negative"] > 0)
    frame["ordered"] = frame["positive"] > frame["negative"]
    frame["exact"] = frame["positive_correct"] & frame["negative_correct"]
    return frame


def outcome_counts(pairs: pd.DataFrame) -> dict[str, int]:
    ordered = pairs["ordered"] & ~pairs["exact"]
    return {
        "pairs": len(pairs),
        "exact": int(pairs["exact"].sum()),
        "ordered_both_called_positive": int((ordered & pairs["positive_correct"]).sum()),
        "ordered_both_called_negative": int((ordered & pairs["negative_correct"]).sum()),
        "not_ordered_same_decision": int(
            (~pairs["ordered"] & (pairs["positive_correct"] ^ pairs["negative_correct"])).sum()
        ),
        "both_wrong": int((~pairs["positive_correct"] & ~pairs["negative_correct"]).sum()),
    }


def successes(run: Run) -> dict[str, pd.Series]:
    pairs = pair_frame(run.predictions)
    texts = run.predictions.set_index("example_id").sort_index()
    return {
        "text": (texts["score"] > 0) == (texts["label"] == POSITIVE),
        "pair exact": pairs["exact"],
        "pair ordered": pairs["ordered"],
    }


def agreement_counts(first: pd.Series, second: pd.Series) -> dict[str, int]:
    if not first.index.equals(second.index):
        raise ValueError("Conditions were evaluated on different examples")
    return {
        "both": int((first & second).sum()),
        "only_first": int((first & ~second).sum()),
        "only_second": int((~first & second).sum()),
        "neither": int((~first & ~second).sum()),
    }


def describe_condition(prefix: str, condition: Condition) -> dict:
    return {f"{prefix}{name}": value for name, value in condition._asdict().items()}


def matched_seeds(first: dict[int, dict], second: dict[int, dict]) -> list[tuple[int, dict, dict]]:
    if len(first) == 1 and len(second) > 1:
        first = dict.fromkeys(second, *first.values())
    if len(second) == 1 and len(first) > 1:
        second = dict.fromkeys(first, *second.values())
    if first.keys() != second.keys():
        raise ValueError("Conditions have different seeds")
    return [(seed, first[seed], second[seed]) for seed in sorted(first)]


def agreement_rows(
    runs: dict[Condition, list[Run]], comparisons: list[tuple[Condition, Condition]], dataset: str
) -> list[dict]:
    correct = {
        condition: {run.identity["seed"]: successes(run) for run in runs[condition]}
        for condition in {item for pair in comparisons for item in pair}
    }
    rows = []
    for first, second in comparisons:
        for seed, one, other in matched_seeds(correct[first], correct[second]):
            for unit in UNITS:
                counts = agreement_counts(one[unit], other[unit])
                rows.append(
                    {
                        "dataset": dataset,
                        **describe_condition("first_", first),
                        **describe_condition("second_", second),
                        "seed": seed,
                        "unit": unit,
                        **counts,
                    }
                )
    return rows


def band_interval(values: np.ndarray, groups: int) -> tuple[float, float]:
    if groups < MINIMUM_GROUPS:
        return float("nan"), float("nan")
    result = estimate(values[:, 0], values[:, 1:].mean(axis=0), groups)
    return result.low_95, result.high_95


def stratum_rows(
    runs: dict[Condition, list[Run]], bands: pd.DataFrame, pair_groups: pd.Series, design: Design, dataset: str
) -> list[dict]:
    rows = []
    codes = pair_groups.loc[bands.index].to_numpy()
    for condition, members in sorted(runs.items()):
        tables = [pair_frame(run.predictions).loc[bands.index] for run in members]
        measured = {
            "pairwise_accuracy": [table["ordered"].to_numpy(float) for table in tables],
            "pair_exact_match": [table["exact"].to_numpy(float) for table in tables],
            "accuracy": [
                (table["positive_correct"].to_numpy(float) + table["negative_correct"].to_numpy(float)) / 2
                for table in tables
            ],
        }
        outcomes = np.concatenate([np.stack(tables) for tables in measured.values()])
        for measure in bands.columns.astype(str):
            for band, positions in bands.groupby(measure).indices.items():
                inside = codes[positions]
                totals = design.weights @ np.bincount(inside, minlength=design.group_count)
                sums = np.zeros((design.group_count, len(outcomes)))
                np.add.at(sums, inside, outcomes[:, positions].T)
                shares = ratio(design.weights @ sums, totals[:, None])[totals > 0].T
                for metric, values in zip(measured, np.split(shares, len(measured))):
                    low, high = band_interval(values, len(np.unique(inside)))
                    rows.append(
                        {
                            "dataset": dataset,
                            **condition._asdict(),
                            "measure": measure,
                            "band": band,
                            "pairs": len(positions),
                            "metric": metric,
                            "mean": values[:, 0].mean(),
                            "low_95": low,
                            "high_95": high,
                        }
                    )
    return rows


def usual_success(members: list[Run]) -> pd.Series:
    return pd.DataFrame([pair_frame(run.predictions)["exact"] for run in members]).mean() > MAJORITY


def sample_cases(first: pd.Series, second: pd.Series, bands: pd.Series, size: int, seed: int) -> pd.DataFrame:
    if not first.index.equals(second.index):
        raise ValueError("Conditions were evaluated on different pairs")
    pattern = np.select([first & second, first & ~second, ~first & second], SAMPLED_PATTERNS[:3], SAMPLED_PATTERNS[3])
    frame = pd.DataFrame({"pattern": pattern, "band": bands.loc[first.index].to_numpy()}, index=first.index)
    shuffled = frame.sort_index().sample(frac=1, random_state=seed)
    chosen = shuffled.groupby(["pattern", "band"]).head(size)
    available = frame.groupby(["pattern", "band"]).size().rename("available")
    return chosen.join(available, on=["pattern", "band"]).sort_values(["pattern", "band"], kind="stable").reset_index()

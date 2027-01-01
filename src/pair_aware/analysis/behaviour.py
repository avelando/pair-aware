from collections.abc import Iterable
from itertools import product

import numpy as np
import pandas as pd

from pair_aware.analysis.contrasts import Condition, Contrast, Pair
from pair_aware.analysis.errors import band_interval
from pair_aware.analysis.inference import TOLERANCE, estimate
from pair_aware.analysis.resampling import Design, ratio
from pair_aware.results.loader import Run
from pair_aware.schema import NEGATIVE, POSITIVE

OUTCOMES = ("exact", "ordered_one_side", "not_ordered", "probability_gap", "accuracy")
HARD, EASY = 0.2, 0.8
DIFFICULTY = ("hard", "mixed", "easy")
type Measured = dict[Condition, dict[str, np.ndarray]]
type Bands = dict[str, tuple[np.ndarray, tuple[str, ...]]]


def pair_table(run: Run, pairs: pd.Index) -> dict[str, np.ndarray]:
    sides = [
        run.predictions[run.predictions["label"] == label].set_index("pair_id")[["score", "probability"]]
        for label in (POSITIVE, NEGATIVE)
    ]
    if any(not side.index.is_unique or set(side.index) != set(pairs) for side in sides):
        raise ValueError("Expected complete pairs")
    positive, negative = (side.loc[pairs].to_numpy(dtype=float) for side in sides)
    ordered = positive[:, 0] > negative[:, 0]
    right = (positive[:, 0] > 0).astype(float), (negative[:, 0] <= 0).astype(float)
    exact = right[0] * right[1]
    return {
        "exact": exact,
        "ordered_one_side": ordered - exact,
        "not_ordered": 1.0 - ordered,
        "probability_gap": positive[:, 1] - negative[:, 1],
        "accuracy": (right[0] + right[1]) / 2,
    }


def measure(runs: dict[Condition, list[Run]], pairs: pd.Index) -> Measured:
    found = {}
    for condition, members in runs.items():
        tables = [pair_table(run, pairs) for run in members]
        found[condition] = {name: np.stack([table[name] for table in tables]) for name in OUTCOMES}
    return found


def shares(values: np.ndarray, groups: np.ndarray, design: Design) -> np.ndarray:
    sums = np.zeros((design.group_count, len(values)))
    np.add.at(sums, groups, values.T)
    totals = design.weights @ np.bincount(groups, minlength=design.group_count)
    result = ratio(design.weights @ sums, totals[:, None]).T
    result[:, totals == 0] = np.nan
    return result


def gap(pairs: Iterable[Pair], measured: Measured, outcome: str) -> np.ndarray:
    return np.mean([measured[first][outcome] - measured[second][outcome] for first, second in pairs], axis=0)


def level_rows(measured: Measured, groups: np.ndarray, design: Design) -> list[dict]:
    rows = []
    for condition, outcomes in sorted(measured.items()):
        for outcome, values in outcomes.items():
            found = shares(values, groups, design)
            result = estimate(found[:, 0], found[:, 1:].mean(axis=0), design.group_count)
            rows.append(
                {
                    **condition._asdict(),
                    "outcome": outcome,
                    "seeds": result.seeds,
                    "mean": result.difference,
                    "low_95": result.low_95,
                    "high_95": result.high_95,
                }
            )
    return rows


def contrast_rows(measured: Measured, contrasts: list[Contrast], groups: np.ndarray, design: Design) -> list[dict]:
    rows = []
    for contrast in contrasts:
        for outcome in OUTCOMES:
            difference = gap(contrast.plus, measured, outcome)
            if contrast.minus:
                difference = difference - gap(contrast.minus, measured, outcome)
            found = shares(difference, groups, design)
            result = estimate(found[:, 0], found[:, 1:].mean(axis=0), design.group_count)
            rows.append({"family": contrast.family, "contrast": contrast.name, "outcome": outcome, **result.record()})
    return rows


def difficulty(exact: np.ndarray) -> np.ndarray:
    return np.array(DIFFICULTY)[np.digitize(exact.mean(axis=0), [HARD + TOLERANCE, EASY - TOLERANCE])]


def band_rows(
    measured: Measured,
    contrasts: list[Contrast],
    bands: Bands,
    groups: np.ndarray,
    design: Design,
    outcomes: Iterable[str] = ("accuracy", "exact"),
) -> list[dict]:
    rows = []
    for contrast, outcome in product(contrasts, outcomes):
        difference = gap(contrast.plus, measured, outcome)
        for name, (labels, order) in bands.items():
            found, sizes = {}, {}
            for band in order:
                inside = np.flatnonzero(labels == band)
                if not len(inside):
                    continue
                found[band] = shares(difference[:, inside], groups[inside], design)
                sizes[band] = len(inside), len(np.unique(groups[inside]))
            for band, values in found.items():
                kept = values[:, ~np.isnan(values).any(axis=0)]
                low, high = band_interval(kept, sizes[band][1])
                rows.append(
                    {
                        "contrast": contrast.name,
                        "outcome": outcome,
                        "measure": name,
                        "band": band,
                        "pairs": sizes[band][0],
                        "difference": kept[:, 0].mean(),
                        "low_95": low,
                        "high_95": high,
                    }
                )
            if order[0] in found and order[-1] in found:
                values = found[order[-1]] - found[order[0]]
                kept = values[:, ~np.isnan(values).any(axis=0)]
                smallest = min(sizes[order[0]][1], sizes[order[-1]][1])
                low, high = band_interval(kept, smallest)
                rows.append(
                    {
                        "contrast": contrast.name,
                        "outcome": outcome,
                        "measure": name,
                        "band": f"{order[-1]} - {order[0]}",
                        "pairs": sizes[order[0]][0] + sizes[order[-1]][0],
                        "difference": kept[:, 0].mean(),
                        "low_95": low,
                        "high_95": high,
                    }
                )
    return rows


def correct_texts(runs: list[Run]) -> np.ndarray:
    frames = [run.predictions.set_index("example_id").sort_index() for run in runs]
    if any(not frame.index.equals(frames[0].index) for frame in frames):
        raise ValueError("Runs were evaluated on different texts")
    return np.stack([((frame["score"] > 0) == (frame["label"] == POSITIVE)).to_numpy() for frame in frames])


def excess_disagreement(distances: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    different = ~np.eye(len(first), dtype=bool)
    across = distances[np.ix_(first, second)][different].mean()
    inside = [distances[np.ix_(side, side)][different].mean() for side in (first, second)]
    return float(across - np.mean(inside))


def change_row(first: np.ndarray, second: np.ndarray) -> dict:
    size = len(first)
    if len(second) != size or size < 2:
        raise ValueError("Both conditions need the same two or more seeds")
    joint = np.vstack([first, second]).astype(float)
    distances = np.abs(joint[:, None, :] - joint[None, :, :]).mean(axis=2)
    different = ~np.eye(size, dtype=bool)
    corrected = np.stack([(right & ~first).mean(axis=1) for right in second])[different].mean()
    broken = np.stack([(~right & first).mean(axis=1) for right in second])[different].mean()
    base = np.arange(size)
    observed = excess_disagreement(distances, base, base + size)
    swaps = [(0, *signs) for signs in product((0, 1), repeat=size - 1)]
    values = np.array(
        [excess_disagreement(distances, base + size * np.array(s), base + size * (1 - np.array(s))) for s in swaps]
    )
    return {
        "seeds": size,
        "texts": first.shape[1],
        "corrected": float(corrected),
        "broken": float(broken),
        "changed_between_conditions": float(corrected + broken),
        "changed_between_seeds_first": float(distances[:size, :size][different].mean()),
        "changed_between_seeds_second": float(distances[size:, size:][different].mean()),
        "excess": observed,
        "p_seed_swap": float(np.mean(values >= observed - TOLERANCE)),
        "always_right_first_never_second": float((first.all(axis=0) & ~second.any(axis=0)).mean()),
        "always_right_second_never_first": float((second.all(axis=0) & ~first.any(axis=0)).mean()),
    }


def partner_slope(scores: list[np.ndarray], similarity: list[float]) -> np.ndarray:
    centred = np.array(similarity) - np.mean(similarity)
    weights = centred / (centred**2).sum()
    return np.tensordot(weights, np.stack(scores), axes=1)

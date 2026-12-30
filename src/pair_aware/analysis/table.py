import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pair_aware.analysis.contrasts import CURVE, FULL, REDUCED, TRANSFORMER, Condition, Contrast
from pair_aware.analysis.inference import Estimate, estimate, swap_permutation
from pair_aware.analysis.resampling import Design, decision_counts, run_metrics
from pair_aware.results.layout import FITTED, HISTORY_FILE
from pair_aware.results.loader import Run

NOT_LEARNING = 0.95 * math.log(2)


@dataclass
class Table:
    design: Design
    values: dict[Condition, dict[str, np.ndarray]] = field(default_factory=dict)
    counts: dict[Condition, np.ndarray] = field(default_factory=dict)
    seeds: dict[Condition, tuple[int, ...]] = field(default_factory=dict)
    not_learning: dict[Condition, set[int]] = field(default_factory=dict)


def condition_of(run: Run) -> Condition:
    model = run.config.get("baseline") or TRANSFORMER
    fraction = round(100 * run.config["nominal_fraction"])
    return Condition(model, run.identity["strategy"], run.identity["loss"], fraction)


def failed_to_learn(run: Run) -> bool:
    path = run.path / HISTORY_FILE
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        final = list(csv.DictReader(handle))[-1]
    return float(final["train_ce"]) >= NOT_LEARNING


def group_runs(runs: list[Run]) -> dict[Condition, list[Run]]:
    grouped: dict[Condition, list[Run]] = defaultdict(list)
    for run in runs:
        grouped[condition_of(run)].append(run)
    for condition, members in grouped.items():
        members.sort(key=lambda run: run.identity["seed"])
        seeds = [run.identity["seed"] for run in members]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seeds for {condition}")
    return dict(grouped)


def add_curves(table: Table, fractions: dict[Condition, list[float]]) -> None:
    for condition in [item for item in table.values if item.fraction == FULL]:
        points = [condition._replace(fraction=value) for value in (*REDUCED, FULL)]
        if not all(point in table.values for point in points):
            continue
        size = max(len(table.seeds[point]) for point in points)
        positions = np.stack([np.log(np.resize(fractions[point], size)) for point in points])
        steps = np.diff(positions, axis=0) / (positions[-1] - positions[0])
        areas = {}
        for name in table.values[condition]:
            heights = np.stack([np.broadcast_to(table.values[point][name], (size, *_draws(table))) for point in points])
            areas[name] = (steps[:, :, None] * (heights[1:] + heights[:-1]) / 2).sum(axis=0)
        area = condition._replace(fraction=CURVE)
        table.values[area] = areas
        table.seeds[area] = max((table.seeds[point] for point in points), key=len)
        table.not_learning[area] = set().union(*(table.not_learning[point] for point in points))


def _draws(table: Table) -> tuple[int]:
    return (table.design.weights.shape[0],)


def build_table(runs: list[Run], design: Design, keep: pd.Index | None = None) -> Table:
    table, fractions = Table(design), {}
    for condition, members in group_runs(runs).items():
        frames = [run.predictions for run in members]
        if keep is not None:
            frames = [frame[frame["example_id"].isin(keep)] for frame in frames]
        thresholds = [run.metrics.get(FITTED, {}).get("threshold") for run in members]
        measured = [run_metrics(frame, design, threshold) for frame, threshold in zip(frames, thresholds)]
        table.values[condition] = {name: np.stack([item[name] for item in measured]) for name in measured[0]}
        table.counts[condition] = np.stack([decision_counts(frame, design) for frame in frames])
        table.seeds[condition] = tuple(run.identity["seed"] for run in members)
        table.not_learning[condition] = {run.identity["seed"] for run in members if failed_to_learn(run)}
        fractions[condition] = [run.config["effective_fraction"] for run in members]
    add_curves(table, fractions)
    return table


def shared_seeds(table: Table, contrast: Contrast) -> tuple[int, ...]:
    repeated = {table.seeds[item] for item in contrast.conditions if len(table.seeds[item]) > 1}
    if len(repeated) > 1:
        raise ValueError(f"Conditions of {contrast.name} have different seeds")
    return repeated.pop() if repeated else next(iter({table.seeds[item] for item in contrast.conditions}))


def matched(table: Table, contrast: Contrast, metric: str, excluded: set[int]) -> tuple[np.ndarray, np.ndarray]:
    seeds = shared_seeds(table, contrast)
    kept = [index for index, seed in enumerate(seeds) if seed not in excluded]

    def scores(condition: Condition) -> np.ndarray:
        values = table.values[condition][metric]
        return np.broadcast_to(values, (len(seeds), values.shape[1]))[kept]

    difference = np.mean([scores(first) - scores(second) for first, second in contrast.plus], axis=0)
    if contrast.minus:
        difference = difference - np.mean([scores(first) - scores(second) for first, second in contrast.minus], axis=0)
    return difference[:, 0], difference[:, 1:].mean(axis=0)


def affected_seeds(table: Table, contrast: Contrast) -> set[int]:
    return set().union(*(table.not_learning[item] for item in contrast.conditions))


def compare(
    table: Table, contrast: Contrast, metric: str, margin: float | None = None, excluded: set[int] | None = None
) -> Estimate | None:
    if any(metric not in table.values[item] for item in contrast.conditions):
        return None
    differences, resampled = matched(table, contrast, metric, excluded or set())
    if not len(differences):
        return None
    return estimate(differences, resampled, table.design.group_count, margin)


def levels(table: Table, contrast: Contrast, metric: str) -> tuple[float, float]:
    if contrast.minus:
        return float("nan"), float("nan")
    sides = zip(*contrast.plus)
    first, second = (
        float(np.mean([table.values[item][metric][:, 0].mean() for item in conditions])) for conditions in sides
    )
    return first, second


def permutation_p(table: Table, contrast: Contrast, draws: int, seed: int) -> float:
    if contrast.minus or any(item.fraction == CURVE for item in contrast.conditions):
        return float("nan")
    size = len(shared_seeds(table, contrast))

    def repeated(condition: Condition) -> np.ndarray:
        counts = table.counts[condition]
        return np.broadcast_to(counts, (size, *counts.shape[1:]))

    return swap_permutation([(repeated(first), repeated(second)) for first, second in contrast.plus], draws, seed)

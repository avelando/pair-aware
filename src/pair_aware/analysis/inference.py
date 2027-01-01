from dataclasses import asdict, dataclass
from itertools import product
from math import sqrt

import numpy as np
from scipy import stats

from pair_aware.analysis.resampling import macro_f1

TOLERANCE = 1e-12
PERMUTATION_BLOCK = 500
EXACT_SEEDS = 12
SIGN_DRAWS = 20_000
SIGN_SEED = 20261230


@dataclass(frozen=True)
class Estimate:
    difference: float
    training_variance: float
    evaluation_variance: float
    degrees_of_freedom: float
    low_95: float
    high_95: float
    low_90: float
    high_90: float
    p_value: float
    p_equivalence: float
    standardized: float
    seeds: int
    seeds_positive: int
    seeds_negative: int
    p_sign_flip: float

    def record(self) -> dict:
        return asdict(self)


def satterthwaite(training: float, evaluation: float, seeds: int, groups: int) -> float:
    parts = evaluation**2 / (groups - 1)
    if training > 0:
        parts += training**2 / (seeds - 1)
    return (training + evaluation) ** 2 / parts


def sign_flip(differences: np.ndarray) -> float:
    if len(differences) < 2:
        return float("nan")
    exact = len(differences) <= EXACT_SEEDS
    if exact:
        signs = np.array(list(product((1, -1), repeat=len(differences))))
    else:
        signs = np.random.default_rng(SIGN_SEED).choice((1, -1), size=(SIGN_DRAWS, len(differences)))
    reached = int((np.abs(signs @ differences) >= abs(differences.sum()) - TOLERANCE).sum())
    return reached / len(signs) if exact else (reached + 1) / (len(signs) + 1)


def standardized_difference(differences: np.ndarray) -> float:
    if len(differences) < 2 or differences.std(ddof=1) <= TOLERANCE:
        return float("nan")
    correction = 1 - 3 / (4 * (len(differences) - 1) - 1)
    return float(correction * differences.mean() / differences.std(ddof=1))


def equivalence_p(difference: float, error: float, degrees: float, margin: float | None) -> float:
    if margin is None:
        return float("nan")
    if error == 0:
        return 0.0 if abs(difference) < margin else 1.0
    lower = stats.t.sf((difference + margin) / error, degrees)
    upper = stats.t.sf((margin - difference) / error, degrees)
    return float(max(lower, upper))


def estimate(differences: np.ndarray, resampled: np.ndarray, groups: int, margin: float | None = None) -> Estimate:
    seeds = len(differences)
    difference = float(differences.mean())
    training = float(differences.var(ddof=1)) / seeds if seeds > 1 else 0.0
    evaluation = float(resampled.var(ddof=1))
    error = sqrt(training + evaluation)
    degrees = satterthwaite(training, evaluation, seeds, groups) if error > 0 else float("nan")
    wide, narrow = (stats.t.ppf(level, degrees) * error if error > 0 else 0.0 for level in (0.975, 0.95))
    if error > 0:
        p_value = float(2 * stats.t.sf(abs(difference) / error, degrees))
    else:
        p_value = 1.0 if abs(difference) <= TOLERANCE else 0.0
    return Estimate(
        difference=difference,
        training_variance=training,
        evaluation_variance=evaluation,
        degrees_of_freedom=float(degrees),
        low_95=difference - wide,
        high_95=difference + wide,
        low_90=difference - narrow,
        high_90=difference + narrow,
        p_value=p_value,
        p_equivalence=equivalence_p(difference, error, degrees, margin),
        standardized=standardized_difference(differences),
        seeds=seeds,
        seeds_positive=int((differences > TOLERANCE).sum()),
        seeds_negative=int((differences < -TOLERANCE).sum()),
        p_sign_flip=sign_flip(differences),
    )


def holm(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    known = np.flatnonzero(~np.isnan(values))
    order = known[np.argsort(values[known], kind="stable")]
    scaled = values[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def swap_permutation(pairs: list[tuple[np.ndarray, np.ndarray]], draws: int, seed: int) -> float:
    first = np.stack([pair[0] for pair in pairs])
    second = np.stack([pair[1] for pair in pairs])
    totals = first.sum(axis=2), second.sum(axis=2)
    change = np.moveaxis(second - first, 2, 0)
    observed = abs(float((macro_f1(totals[0]) - macro_f1(totals[1])).mean()))
    generator, reached = np.random.default_rng(seed), 0
    for start in range(0, draws, PERMUTATION_BLOCK):
        size = min(PERMUTATION_BLOCK, draws - start)
        swapped = generator.integers(0, 2, size=(size, change.shape[0])).astype(float)
        moved = np.tensordot(swapped, change, axes=(1, 0))
        values = (macro_f1(totals[0] + moved) - macro_f1(totals[1] - moved)).mean(axis=(1, 2))
        reached += int((np.abs(values) >= observed - TOLERANCE).sum())
    return (reached + 1) / (draws + 1)

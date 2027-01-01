import sys
from pathlib import Path

import pytest

from pair_aware.results.loader import Run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import rate_interaction as tool  # noqa: E402


def run(strategy, loss, rate, seed, f1, model="m"):
    identity = {"corpus": "c", "model": model, "strategy": strategy, "loss": loss, "seed": seed}
    return Run(Path("x"), identity, {"settings": {"learning_rate": rate}}, {"f1_macro": f1}, None, {})


def test_effects_are_paired_by_seed_and_the_best_rates_are_compared():
    scores = {
        ("individual", "ce"): {2e-5: (0.80, 0.82), 5e-5: (0.70, 0.72)},
        ("real", "margin"): {2e-5: (0.79, 0.81), 5e-5: (0.84, 0.86)},
    }
    runs = [
        run(*condition, rate, seed, f1)
        for condition, by_rate in scores.items()
        for rate, values in by_rate.items()
        for seed, f1 in zip((7, 11), values)
    ]
    runs.append(run("real", "margin", 2e-5, 7, 0.1, model="other"))
    (row,) = tool.rows_of(tool.scores_of(runs, {"c": "m"}))
    assert row["condition"] == "real margin" and row["2e-05"] == "-1.00 (0.00)" and row["5e-05"] == "14.00 (0.00)"
    assert (row["best rate"], row["best rate of individual"]) == ("5e-05", "2e-05")
    assert float(row["each at its best"]) == pytest.approx(4.0)

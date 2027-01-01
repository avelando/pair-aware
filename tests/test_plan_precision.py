import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_1samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import plan_precision as tool  # noqa: E402


def test_power_equals_the_paired_t_test_without_evaluation_error():
    samples = np.random.default_rng(1).normal(0.5, 0.9, (100_000, 10))
    rejected = (ttest_1samp(samples, 0, axis=1).pvalue < 0.05).mean()
    assert tool.power(0.5, 0.9, 0.0, 10, 500) == pytest.approx(rejected, abs=0.006)


def test_precision_improves_with_seeds_until_the_evaluation_error():
    widths = [tool.half_width(0.8**2, 0.08**2, seeds, 6000, 0.975) for seeds in (10, 30, 3000)]
    assert widths[0] > widths[1] > widths[2] > 1.95 * 0.08


def test_simulated_intervals_keep_the_nominal_coverage(monkeypatch):
    monkeypatch.setattr(tool, "SIMULATIONS", 300)
    monkeypatch.setattr(tool, "DRAWS", 300)
    found = tool.simulate(("porsimplessent", np.full(40, 8), 0.3, 0.3, 0.0))
    assert 0.91 <= found["coverage"] <= 0.99 and found["rejected"] == pytest.approx(1 - found["coverage"])

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pair_aware.analysis import behaviour
from pair_aware.analysis.contrasts import Contrast, neural
from pair_aware.analysis.errors import outcome_counts, pair_frame
from pair_aware.analysis.resampling import Design, build_design

FIRST, SECOND = neural("real", "ce"), neural("random", "ce")


def run_of(quality, seed, pairs=40):
    labels = np.tile([1, 0], pairs)
    scores = quality * (2 * labels - 1) + np.random.default_rng(seed).normal(size=2 * pairs)
    names = np.repeat([f"p{number:02d}" for number in range(pairs)], 2)
    frame = pd.DataFrame({"pair_id": names, "label": labels, "score": scores, "probability": 1 / (1 + np.exp(-scores))})
    frame["example_id"] = frame["pair_id"] + frame["label"].astype(str)
    return SimpleNamespace(predictions=frame)


def prepared(pairs=40):
    index = pd.Index([f"p{number:02d}" for number in range(pairs)])
    groups = pd.Series([f"g{number // 2}" for number in range(pairs)], index=index)
    design = build_design(groups, 200, 5)
    return index, design.groups, design


def test_outcomes_of_a_pair_add_up_and_match_the_existing_counts():
    run, (index, _, _) = run_of(0.4, 1), prepared()
    table = behaviour.pair_table(run, index)
    np.testing.assert_allclose(table["exact"] + table["ordered_one_side"] + table["not_ordered"], 1)
    counts = outcome_counts(pair_frame(run.predictions))
    assert table["exact"].sum() == counts["exact"]
    one_side = counts["ordered_both_called_positive"] + counts["ordered_both_called_negative"]
    assert table["ordered_one_side"].sum() == one_side
    with pytest.raises(ValueError, match="complete pairs"):
        behaviour.pair_table(run, index[:-1])


def test_shares_weigh_pairs_and_mark_draws_without_the_band():
    design = Design(pd.Index(["a", "b", "c"]), np.array([0, 0, 1]), np.array([[1, 1], [2, 0], [0, 2]]))
    found = behaviour.shares(np.array([[1.0, 0.0, 1.0]]), design.groups, design)
    np.testing.assert_allclose(found, [[2 / 3, 0.5, 1.0]])
    only_first = behaviour.shares(np.array([[1.0, 0.0]]), np.array([0, 0]), design)
    np.testing.assert_allclose(only_first, [[0.5, 0.5, np.nan]])


def test_contrasts_and_bands_are_differences_of_means():
    index, groups, design = prepared()
    runs = {FIRST: [run_of(1.5, seed) for seed in range(4)], SECOND: [run_of(0.2, 9 + seed) for seed in range(4)]}
    measured = behaviour.measure(runs, index)
    contrast = Contrast("H", "real - random", ((FIRST, SECOND),))
    rows = {row["outcome"]: row for row in behaviour.contrast_rows(measured, [contrast], groups, design)}
    expected = measured[FIRST]["exact"].mean() - measured[SECOND]["exact"].mean()
    assert rows["exact"]["difference"] == pytest.approx(expected)
    assert rows["exact"]["low_95"] > 0
    labels = np.where(np.arange(40) < 20, "lowest", "highest")
    bands = {"cosine": (labels, ("lowest", "low", "highest"))}
    found = {row["band"]: row for row in behaviour.band_rows(measured, [contrast], bands, groups, design, ["exact"])}
    assert set(found) == {"lowest", "highest", "highest - lowest"}
    change = found["highest"]["difference"] - found["lowest"]["difference"]
    assert found["highest - lowest"]["difference"] == pytest.approx(change)


def test_difficulty_uses_the_share_of_seeds_with_the_exact_pair():
    exact = np.zeros((10, 4))
    exact[:2, 1], exact[:5, 2], exact[:8, 3] = 1, 1, 1
    assert behaviour.difficulty(exact).tolist() == ["hard", "hard", "mixed", "easy"]


def test_changes_equal_direct_counts_over_different_seeds():
    generator = np.random.default_rng(0)
    first, second = generator.random((3, 50)) < 0.7, generator.random((3, 50)) < 0.8
    row = behaviour.change_row(first, second)
    others = [(a, b) for a in range(3) for b in range(3) if a != b]
    assert row["corrected"] == pytest.approx(np.mean([(~first[a] & second[b]).mean() for a, b in others]))
    assert row["broken"] == pytest.approx(np.mean([(first[a] & ~second[b]).mean() for a, b in others]))
    inside = np.mean([(first[a] != first[b]).mean() for a, b in others])
    assert row["changed_between_seeds_first"] == pytest.approx(inside)


def test_excess_disagreement_separates_seed_noise_from_a_change_of_behaviour():
    generator = np.random.default_rng(1)
    chance = generator.uniform(0.2, 1, 400)
    moved = np.where(np.arange(400) % 2, np.clip(chance + 0.3, 0, 1), np.clip(chance - 0.3, 0, 1))
    first, same, other = (generator.random((8, 400)) < value for value in (chance, chance, moved))
    assert behaviour.change_row(first, same)["p_seed_swap"] > 0.05
    changed = behaviour.change_row(first, other)
    assert changed["p_seed_swap"] == pytest.approx(1 / 128)
    assert changed["excess"] == pytest.approx(((chance - moved) ** 2).mean(), abs=0.02)


def test_slope_over_partner_similarity_is_the_regression_slope():
    similarity = [0.2, 0.5, 0.9]
    scores = [np.array([[value, 2 * value]]) for value in (0.1, 0.3, 0.35)]
    slope = np.polyfit(similarity, [0.1, 0.3, 0.35], 1)[0]
    np.testing.assert_allclose(behaviour.partner_slope(scores, similarity), [[slope, 2 * slope]])

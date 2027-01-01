import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss
from test_analysis import examples, scored, store

from pair_aware.analysis import linear_review as tool
from pair_aware.analysis.contrasts import FULL, LINEAR, PAIRED, REDUCED, Condition
from pair_aware.analysis.resampling import build_design


def expected_calibration(labels, probabilities, bins=10):
    places = np.minimum((probabilities * bins).astype(int), bins - 1)
    gaps = [abs((probabilities[places == place] - labels[places == place]).sum()) for place in range(bins)]
    return sum(gaps) / len(labels)


def test_probability_metrics_equal_the_reference_values():
    frame, groups = examples()
    predictions = scored(frame, 0.5, 1)
    found = tool.probability_metrics(predictions, build_design(groups, 20, 3))
    labels, probabilities = predictions["label"].to_numpy(), predictions["probability"].to_numpy()
    assert found["brier_score"][0] == pytest.approx(brier_score_loss(labels, probabilities))
    assert found["calibration_error"][0] == pytest.approx(expected_calibration(labels, probabilities))
    assert len(found["brier_score"]) == 21


def test_correction_uses_full_data_families_and_reads_the_direction():
    row = {"fraction": FULL, "question": "method", "metric": "f1_macro", "difference": -0.1, "p_value": 0.001}
    rows = [row, {**row, "difference": 0.1}, {**row, "metric": "brier_score"}, {**row, "fraction": 10}]
    found = tool.correct(pd.DataFrame([*rows, {**row, "p_value": 0.4}]))
    assert found["outcome"].tolist() == ["worse", "better", "better", "not tested", "inconclusive"]
    assert found["p_holm"].tolist()[:3] == pytest.approx([0.003, 0.003, 0.001]) and np.isnan(found["p_holm"][3])
    assert set(found["evidence"]) == {"retrospective"}


def test_every_linear_model_is_compared_with_its_conventional_version(tmp_path):
    frame, groups = examples(20)
    (tmp_path / "groups").mkdir()
    groups.rename("group_id").rename_axis("example_id").reset_index().to_csv(tmp_path / "groups/c.csv", index=False)
    for fraction in (*REDUCED, FULL):
        for alone, relational in LINEAR.items():
            store(tmp_path / "runs", "c", Condition(alone, "individual", "none", fraction), frame, 1.0, [13])
            for strategy in PAIRED:
                quality = 0.1 if strategy == "real" else 1.0
                condition = Condition(relational, strategy, "pairwise", fraction)
                store(tmp_path / "runs", "c", condition, frame, quality, [13])
    rows = tool.analyse("c", tmp_path / "runs", tmp_path, tmp_path, 50)
    found = pd.DataFrame(rows)
    assert len(found) == 4 * 2 * 5 * len(tool.MEASURES)
    chosen = found[(found["contrast"] == "real - individual") & (found["metric"] == "roc_auc")]
    assert (chosen["difference"] < 0).all()

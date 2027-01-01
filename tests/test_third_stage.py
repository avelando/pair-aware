import json

import numpy as np
import pandas as pd
import pytest
from test_analysis import SEEDS, examples, store
from test_supplementary_analysis import write_groups

from pair_aware.analysis import third_stage as tool
from pair_aware.analysis.contrasts import LOSSES, primary


def test_default_main_comparisons_are_unchanged():
    names = [item.name for item in primary()]
    assert names[0] == "paired, all losses - individual ce"
    assert primary() == primary(LOSSES)
    assert sum(item.family == "H4" for item in primary()) == 3


def test_portuguese_families_have_the_planned_tests():
    main, consistency = tool.portuguese()
    assert [item.family for item in main] == ["H0", "H1", "H2", "H3a", "H3b", "H4", "H4"]
    assert [item.name for item in consistency] == [
        "paired, ce, margin, contrastive - individual ce",
        "real - random, ce, margin, contrastive",
    ]
    assert not any(condition.loss == "logistic" for condition in tool.needed_by(main))


def test_margins_follow_the_rule_fixed_before_the_selection(tmp_path):
    settings = [
        {"corpus": name, "model": model, "family": "ce", "mean": mean}
        for name, values in (("multiblimp_pt", (0.80, 0.95)), ("porsimplessent", (0.60, 0.55)))
        for model, mean in zip(("large", "base"), values)
    ]
    path = tmp_path / "p1.json"
    models = {"multiblimp_pt": "base", "porsimplessent": "large"}
    path.write_text(json.dumps({"settings": settings, "models": models}))
    assert tool.equivalence_margins(path) == {"multiblimp_pt": 0.005, "porsimplessent": 0.01}


@pytest.fixture
def results(tmp_path):
    frame, groups = examples(20)
    alone = frame.assign(pair_id=frame["example_id"])
    evaluation = tmp_path / "evaluation"
    for corpus in {name for names in tool.DATASETS.values() for name in names}:
        single = corpus in tool.SHIFTED
        write_groups(evaluation, corpus, pd.Series(groups.index, index=groups.index) if single else groups)

    def stored(campaign, dataset):
        return tmp_path / campaign / "runs", dataset

    main, others = tool.portuguese()[0], tool.portuguese_secondary()
    for dataset in tool.DATASETS[tool.PORTUGUESE]:
        for condition in tool.needed_by([*main, *others]):
            seeds = SEEDS[:2] if condition.loss in tool.LOSSES else SEEDS[:1]
            store(*stored(tool.PORTUGUESE, dataset), condition, frame, 1.0, seeds)
    for condition in {item._replace(model="transformer") for item in tool.needed_by(tool.closeness()[0])}:
        for corpus in tool.SOURCES:
            for half in tool.HALVES:
                quality = 3.0 if (condition.strategy, half) == ("real", "closest") else 0.3
                store(*stored(tool.CLOSENESS, f"{corpus}_{half}"), condition, frame, quality, SEEDS[:2])
    for condition in tool.needed_by([item for part in tool.paircfr() for item in part]):
        for dataset in tool.DATASETS[tool.PAIRCFR]:
            chosen = alone if dataset in tool.SHIFTED else frame
            store(*stored(tool.PAIRCFR, dataset), condition, chosen, 1.0, SEEDS[:2])
    selection = tmp_path / "p1.json"
    settings = [{"corpus": name, "model": "m", "family": "ce", "mean": 0.7} for name in tool.CONFIRMATORY]
    selection.write_text(json.dumps({"settings": settings, "models": dict.fromkeys(tool.CONFIRMATORY, "m")}))
    tool.main(
        ["--supplementary", str(tmp_path), "--evaluation", str(evaluation), "--selection", str(selection)]
        + ["--draws", "50", "--workers", "1"]
    )
    return {
        (campaign, kind): pd.read_csv(tmp_path / "analysis" / campaign / f"{kind}.csv")
        for campaign in tool.DATASETS
        for kind in ("primary", "contrasts", "levels")
    }


def test_families_evidence_and_pooling(results):
    first = results[tool.PORTUGUESE, "primary"]
    assert first.groupby("family").size().to_dict() == {"C": 4, "H0": 2, "H1": 2, "H2": 2, "H3a": 2, "H3b": 2, "H4": 4}
    assert set(first["evidence"]) == {"confirmatory"} and set(first["dataset"]) == set(tool.CONFIRMATORY)
    assert (
        first[first["family"] != "C"]["margin"].eq(0.01).all() and first[first["family"] == "C"]["margin"].isna().all()
    )
    assert set(results[tool.PORTUGUESE, "contrasts"]["evidence"]) == {"secondary"}

    second = results[tool.CLOSENESS, "primary"]
    assert second.groupby("family").size().to_dict() == {"Q1": 3, "Q2": 3}
    assert (second["difference"] > 0).all()
    parts = results[tool.CLOSENESS, "contrasts"].query("metric == 'f1_macro' and dataset == 'imdb_cad'")
    parts = parts.set_index("contrast")["difference"]
    name = "real - random, ce and margin"
    change = second[(second["family"] == "Q1") & (second["dataset"] == "imdb_cad")]["difference"].item()
    assert change == pytest.approx(parts[f"{name}, closest"] - parts[f"{name}, farthest"])

    third = results[tool.PAIRCFR, "primary"]
    assert len(third) == 3 and set(third["dataset"]) == {tool.POOLED} and set(third["metric"]) == {"accuracy"}
    single = results[tool.PAIRCFR, "contrasts"].query("metric == 'accuracy'")
    for row in third.itertuples():
        each = single[(single["contrast"] == row.contrast) & single["dataset"].isin(tool.SHIFTED)]["difference"]
        assert len(each) == 4 and row.difference == pytest.approx(np.mean(each))

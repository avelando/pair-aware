import json

import numpy as np
import pandas as pd
import pytest
from test_analysis import SEEDS, examples, store
from test_supplementary_analysis import write_groups

from pair_aware.analysis import report
from pair_aware.analysis import third_stage as tool
from pair_aware.analysis.contrasts import LOSSES, primary


def test_default_main_comparisons_are_unchanged():
    names = [item.name for item in primary()]
    assert names[0] == "paired, all losses - individual ce"
    assert primary() == primary(LOSSES)
    assert sum(item.family == "H4" for item in primary()) == 3


def mechanisms(contrast):
    return {condition.loss for condition in contrast.conditions}


def test_main_contrasts_never_average_loss_functions():
    groups = [tool.portuguese(), *(build() for build in tool.BUILDERS.values())]
    for main, _ in groups:
        assert all(len(item.plus) == 1 and len(item.minus) <= 1 for item in main)
    correspondence = [item for main, _ in groups for item in main if item.family in ("K", "Q1", "Q2", "M", "D")]
    assert all(len(mechanisms(item)) == 1 for item in correspondence)


def test_families_have_the_planned_tests():
    main, consistency = tool.portuguese()
    assert [item.family for item in main] == ["B", "O", "K", "U", "T", "LM", "LM", "LP", "LP"]
    assert [item.name for item in main][:5] == [
        "balanced - individual, ce",
        "random - balanced, ce",
        "real - random, margin",
        "margin - ce, real",
        "real margin - individual ce",
    ]
    assert [(item.family, item.name) for item in consistency] == [("C", "real - random, margin")]
    assert [item.family for item in tool.matched_partner()[0]] == ["M", "ML", "ML"]
    assert [item.family for item in tool.paircfr()[0]] == ["R", "R", "D", "D", "D"]
    for main, others in (tool.portuguese()[:1] + (tool.portuguese_secondary(),), tool.closeness(), tool.paircfr()):
        names = [item.name for item in [*main, *others]]
        assert len(names) == len(set(names))


def test_steps_add_up_to_the_reproduction_contrast():
    main = tool.paircfr()[0]
    steps = [item.plus[0] for item in main if item.family == "D"]
    first, last = main[0].plus[0]
    assert steps[0][1] == last and steps[-1][0] == first
    assert all(low[0] == high[1] for low, high in zip(steps, steps[1:]))


def test_equivalence_is_tested_only_when_precision_allows(tmp_path):
    path = tmp_path / "precision.json"
    values = {
        "multiblimp_pt": {"margin": 0.003, "equivalence_tested": False},
        "porsimplessent": {"margin": 0.01, "equivalence_tested": True},
    }
    path.write_text(json.dumps(values))
    assert tool.equivalence_margins(path) == {"multiblimp_pt": None, "porsimplessent": 0.01}


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("third")
    frame, groups = examples(20)
    alone = frame.assign(pair_id=frame["example_id"])
    evaluation = tmp_path / "evaluation"
    for corpus in {name for names in tool.DATASETS.values() for name in names}:
        single = corpus in tool.SHIFTED
        write_groups(evaluation, corpus, pd.Series(groups.index, index=groups.index) if single else groups)

    def stored(campaign, dataset):
        return tmp_path / campaign / "runs", dataset

    main, others = tool.portuguese()[0], tool.portuguese_secondary()
    fewer, more = SEEDS[:2], SEEDS[:3]
    for dataset in tool.DATASETS[tool.PORTUGUESE]:
        for condition in tool.needed_by([*main, *others]):
            seeds = SEEDS[:2] if condition.loss in tool.LOSSES else SEEDS[:1]
            store(*stored(tool.PORTUGUESE, dataset), condition, frame, 1.0, seeds)
    for condition in {
        item._replace(model="transformer")
        for item in tool.needed_by([item for part in tool.closeness() for item in part])
    }:
        for corpus in tool.SOURCES:
            for half in tool.HALVES:
                quality = 3.0 if (condition.strategy, half) == ("real", "closest") else 0.3
                store(*stored(tool.CLOSENESS, f"{corpus}_{half}"), condition, frame, quality, SEEDS[:2])
    for condition in tool.needed_by([item for part in tool.paircfr() for item in part]):
        for dataset in tool.DATASETS[tool.PAIRCFR]:
            chosen = alone if dataset in tool.SHIFTED else frame
            seeds = more if condition.loss == "contrastive" else fewer
            store(*stored(tool.PAIRCFR, dataset), condition, chosen, 1.0, seeds)
    for condition in tool.needed_by([item for part in tool.matched_partner() for item in part]):
        seeds = fewer if condition.model == "transformer" else fewer[:1]
        if condition.strategy == "matched":
            store(*stored(tool.MATCHED, "fakebr"), condition, frame, 0.5, seeds)
        else:
            store(tmp_path / "official", "fakebr", condition, frame, 2.0, seeds[:1])
            if len(seeds) > 1:
                store(*stored(tool.MORE_SEEDS, "fakebr"), condition, frame, 2.0, seeds[1:])
    precision = tmp_path / "precision.json"
    tested = {name: {"margin": 0.01, "equivalence_tested": name == "porsimplessent"} for name in tool.CONFIRMATORY}
    precision.write_text(json.dumps(tested))
    tool.main(
        ["--supplementary", str(tmp_path), "--evaluation", str(evaluation), "--precision", str(precision)]
        + ["--official", str(tmp_path / "official"), "--draws", "50", "--workers", "1"]
    )
    return tmp_path / "analysis"


@pytest.fixture(scope="module")
def results(analysed):
    return {
        (campaign, kind): pd.read_csv(analysed / campaign / f"{kind}.csv")
        for campaign in tool.DATASETS
        for kind in ("primary", "contrasts", "levels")
    }


def test_families_evidence_and_pooling(results):
    first = results[tool.PORTUGUESE, "primary"]
    assert first.groupby("family").size().to_dict() == {
        "B": 2,
        "C": 2,
        "K": 2,
        "LM": 4,
        "LP": 4,
        "O": 2,
        "T": 2,
        "U": 2,
    }
    assert set(first["evidence"]) == {"confirmatory"} and set(first["dataset"]) == set(tool.CONFIRMATORY)
    tested = first[first["margin"].notna()]
    assert set(tested["dataset"]) == {"porsimplessent"} and "C" not in set(tested["family"])
    assert (first["p_holm_campaign"] >= first["p_holm"] - 1e-12).all()
    others = results[tool.PORTUGUESE, "contrasts"]
    assert set(others["evidence"]) == {"secondary"}
    assert not others.duplicated(["dataset", "contrast", "metric"]).any()
    shared = others.merge(first, on=["dataset", "contrast", "metric"])
    assert shared.empty

    second = results[tool.CLOSENESS, "primary"]
    assert second.groupby("family").size().to_dict() == {"Q1": 6, "Q2": 3}
    chosen = second[second["dataset"] == "imdb_cad"].set_index("contrast")["difference"]
    name = "real - random, margin"
    assert chosen[f"({name}) on closest - on farthest"] == pytest.approx(
        chosen[f"{name}, closest"] - chosen[f"{name}, farthest"]
    )
    assert (second[second["family"] == "Q2"]["difference"] > 0).all()

    matched = results[tool.MATCHED, "primary"]
    assert matched.groupby("family").size().to_dict() == {"M": 1, "ML": 2} and (matched["difference"] > 0).all()

    third = results[tool.PAIRCFR, "primary"].set_index("contrast")
    assert len(third) == 5 and set(third["dataset"]) == {tool.POOLED} and set(third["metric"]) == {"accuracy"}
    assert third["seeds"].to_dict()["contrastive - ce, real"] == 2
    assert third["seeds"].drop("contrastive - ce, real").eq(3).all()
    total = third.loc["real - individual, contrastive", "difference"]
    assert total == pytest.approx(third.loc[third["family"] == "D", "difference"].sum())
    single = results[tool.PAIRCFR, "contrasts"].query("metric == 'accuracy'")
    for name, row in third.iterrows():
        each = single[(single["contrast"] == name) & single["dataset"].isin(tool.SHIFTED)]["difference"]
        assert len(each) == 4 and row["difference"] == pytest.approx(np.mean(each))


def test_tables_and_figures_come_from_the_analyses(analysed, results, tmp_path):
    made = report.third_tables(analysed)
    tests = made["third_stage_tests"]
    assert len(tests) == sum(len(results[name, "primary"]) for name in tool.DATASETS)
    assert set(made) == {"third_stage_tests", "paircfr_accuracy", "portuguese_pairs_levels", "pair_closeness_levels"}
    drawn = report.third_figures(analysed)
    source = results[tool.PAIRCFR, "primary"].set_index("contrast")["difference"]
    shown = drawn["paircfr"].query("dataset == @tool.POOLED").set_index("contrast")["difference"]
    assert shown.loc[source.index].tolist() == pytest.approx((100 * source).tolist(), abs=1e-4)
    figures = pytest.importorskip("pair_aware.analysis.figures")
    (tmp_path / "data").mkdir()
    for name, frame in drawn.items():
        frame.to_csv(tmp_path / "data" / f"{name}.csv", index=False)
    written = {path.name for path in figures.draw(tmp_path)}
    assert written == {f"{name}.{kind}" for name in drawn for kind in figures.FORMATS}

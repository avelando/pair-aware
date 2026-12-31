import json

import numpy as np
import pandas as pd
import pytest
from test_analysis import SEEDS, examples, store

from pair_aware.analysis import supplementary as tool
from pair_aware.analysis.contrasts import TRANSFORMER
from pair_aware.results.loader import load_runs

NEW = (103, 107)


def original(condition):
    return condition._replace(model=condition.model.split("@")[0].removesuffix(tool.FULL_UPDATES))


def conditions(campaign, suffix=None):
    found = set().union(*(item.conditions for item in tool.contrasts_of(campaign)))
    if suffix is None:
        return {item for item in found if original(item) == item}
    return {original(item) for item in found if item.model.endswith(suffix)}


def write_groups(evaluation, corpus, groups):
    (evaluation / corpus).mkdir(parents=True)
    rows = [json.dumps({"example_id": key, "group_id": value, "text": "x"}) for key, value in groups.items()]
    (evaluation / corpus / "test.jsonl").write_text("\n".join(rows))


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "INTERNAL", ("paradetox",))
    datasets = dict.fromkeys(tool.DATASETS, ("paradetox",))
    datasets |= {tool.VARIANTS: ("fakebr",), tool.SEEDS: ("paradetox", "civil_comments")}
    monkeypatch.setattr(tool, "DATASETS", datasets)
    frame, groups = examples(20)
    official, own = tmp_path / "official", tmp_path / "supplementary"
    for corpus in ("paradetox", "fakebr"):
        write_groups(tmp_path / "evaluation", corpus, groups)
    alone = frame.assign(pair_id=frame["example_id"])
    write_groups(tmp_path / "evaluation", "civil_comments", pd.Series(groups.index, index=groups.index))
    scarce = {item for item in conditions(tool.SCARCE) if item.loss in tool.RANKING and item.fraction < 100}
    known = conditions(tool.SCARCE) | conditions(tool.SEEDS) | conditions(tool.UPDATES)
    for condition in known - scarce:
        store(official, "paradetox", condition, frame, 1.0, SEEDS[:2])
    for condition in scarce:
        store(own / tool.SCARCE / "runs", "paradetox", condition, frame, 0.5, SEEDS[:2])
    for condition in conditions(tool.UPDATES, tool.FULL_UPDATES):
        store(own / tool.UPDATES / "runs", "paradetox", condition, frame, 3.0, SEEDS[:2])
    for condition in conditions(tool.SEEDS):
        store(own / tool.SEEDS / "runs", "paradetox", condition, frame, 1.0, NEW)
        store(own / tool.SEEDS / "runs", "civil_comments", condition, alone, 1.0, NEW)
    for condition in conditions(tool.VARIANTS):
        seeds = SEEDS[:1] if condition.loss == "none" else SEEDS[:2]
        store(official, "fakebr", condition, frame, 2.0, seeds)
        for quality, variant in zip((1.0, 0.1), tool.VARIANT_NAMES):
            store(own / tool.VARIANTS / "runs", variant, condition, frame, quality, seeds)
    options = ["--official", str(official), "--supplementary", str(own), "--draws", "50", "--workers", "1"]
    tool.main([*options, "--evaluation", str(tmp_path / "evaluation")])
    return official, own


def scores(root, corpus, strategy, loss, fraction):
    return {
        run.identity["seed"]: run.metrics["f1_macro"]
        for run in load_runs(root, corpus)[0]
        if (run.identity["strategy"], run.identity["loss"]) == (strategy, loss)
        and run.config["nominal_fraction"] == fraction
        and run.config["baseline"] is None
    }


def difference(own, campaign, name, dataset):
    table = pd.read_csv(own / "analysis" / campaign / "contrasts.csv")
    row = table[(table["contrast"] == name) & (table["metric"] == "f1_macro") & (table["dataset"] == dataset)]
    assert set(table["evidence"]) == {"supplementary"}
    return row["difference"].item()


def test_each_campaign_is_compared_with_the_intended_runs(results):
    official, own = results
    after = scores(own / tool.UPDATES / "runs", "paradetox", "real", "ce", 0.1)
    before = scores(official, "paradetox", "real", "ce", 0.1)
    full = scores(official, "paradetox", "real", "ce", 1.0)
    for name, reference in (
        ("updates of 100% - own updates, real ce, 10%", before),
        ("10% - 100% of the data, same updates, real ce", full),
    ):
        expected = np.mean([after[seed] - reference[seed] for seed in SEEDS[:2]])
        assert difference(own, tool.UPDATES, name, "paradetox") == pytest.approx(expected)
    ranking = [scores(own / tool.SCARCE / "runs", "paradetox", name, "margin", 0.25) for name in ("random", "real")]
    plain = [scores(official, "paradetox", name, "ce", 0.25) for name in ("random", "real")]
    expected = np.mean([ranking[side][seed] - plain[side][seed] for side in (0, 1) for seed in SEEDS[:2]])
    assert difference(own, tool.SCARCE, "margin - ce, random and real, 25%", "paradetox") == pytest.approx(expected)
    changed = scores(own / tool.VARIANTS / "runs", "fakebr_unpunctuated", "balanced", "ce", 1.0)
    reference = scores(official, "fakebr", "balanced", "ce", 1.0)
    expected = np.mean([changed[seed] - reference[seed] for seed in SEEDS[:2]])
    assert difference(own, tool.VARIANTS, "fakebr_unpunctuated - fakebr, balanced ce", "fakebr") == pytest.approx(
        expected
    )


def test_new_seeds_are_joined_to_the_official_ones_and_also_read_alone(results):
    _, own = results
    table = pd.read_csv(own / "analysis" / tool.SEEDS / "primary.csv")
    assert table.groupby("seed_set")["seeds"].unique().map(list).to_dict() == {"all ten": [4], "five new": [2]}
    assert set(table["family"]) == {"H0", "H1", "H2", "H3a", "H3b", "H4"}
    assert (table["margin"] == tool.MARGINS["paradetox"]).all()
    for _, rows in table.groupby(["seed_set", "family"]):
        assert (rows["p_holm"] <= np.minimum(rows["p_value"] * len(rows), 1) + 1e-12).all()
    external = pd.read_csv(own / "analysis" / tool.SEEDS / "contrasts.csv").query("dataset == 'civil_comments'")
    assert set(external["seeds"]) == {2}
    assert "pairwise_accuracy" not in set(external["metric"])
    assert external["margin"].isna().all()


def test_missing_runs_stop_the_analysis(tmp_path):
    with pytest.raises(ValueError, match="Missing or incomplete"):
        tool.load(tmp_path, "paradetox")


def test_names_of_comparisons_are_unique():
    for campaign in tool.DATASETS:
        names = [(item.family, item.name) for item in tool.contrasts_of(campaign)]
        assert len(names) == len(set(names))
        assert all(item.model.startswith(TRANSFORMER) or campaign == tool.VARIANTS for item in conditions(campaign))

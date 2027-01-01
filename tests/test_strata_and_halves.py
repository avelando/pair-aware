import csv

import numpy as np
import pandas as pd
import pytest
from test_analysis import SEEDS, examples, store
from test_supplementary_analysis import write_groups

from pair_aware.analysis import describe_halves as halves
from pair_aware.analysis import strata as tool
from pair_aware.analysis.contrasts import neural
from pair_aware.analysis.third_stage import needed_by
from pair_aware.data.storage import write_examples
from pair_aware.schema import Example


def test_length_cue_compares_the_two_sides_of_each_pair():
    texts = [("a", 1, "one two three"), ("a", 0, "one two"), ("b", 1, "one"), ("b", 0, "one two"), ("c", 1, "x y")]
    frame = pd.DataFrame([*texts, ("c", 0, "z w")], columns=["pair_id", "label", "text"])
    assert tool.length_cue(frame).to_dict() == dict(zip("abc", ("positive longer", "positive shorter", "same length")))


def test_wrong_forms_are_known_only_from_training(tmp_path):
    path = tmp_path / "data.tsv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerows([("phenomenon", "swap_head"), ("SV-#", "Foram"), ("SV-P", "foram"), ("SP-G", "vista")])
    pairs = pd.Index(["multiblimp_pt:2", "multiblimp_pt:3"])
    found = tool.agreement_strata(pairs, {"multiblimp_pt:1"}, path)
    assert found["phenomenon"].tolist() == ["SV-P", "SP-G"]
    assert found["wrong_form"].tolist() == ["seen in training", "new"]


def test_strata_only_use_simple_transformer_contrasts():
    for campaign in tool.DATASETS:
        found = tool.contrasts_of(campaign)
        assert found and all(not item.minus for item in found)
        assert {side.model.split("@")[0] for side in needed_by(found)} == {"transformer"}


def test_weighted_strata_rebuild_the_overall_difference(tmp_path):
    frame, groups = examples(40)
    root = tmp_path / tool.CLOSENESS / "runs"
    write_groups(tmp_path / "evaluation", "imdb_cad", groups)
    for condition in {item._replace(model="transformer") for item in needed_by(tool.contrasts_of(tool.CLOSENESS))}:
        for half in tool.HALVES:
            store(
                root,
                f"imdb_cad_{half}",
                condition,
                frame,
                2.0 if condition == neural("real", "margin") else 0.3,
                SEEDS[:2],
            )
    labels = np.where(np.arange(40) < 12, tool.LENGTH_CUE[0], tool.LENGTH_CUE[2])
    stored = tmp_path / "analysis" / "strata" / "imdb_cad.csv"
    stored.parent.mkdir(parents=True)
    pd.DataFrame({"pair_id": frame["pair_id"].unique(), "length_cue": labels}).to_csv(stored, index=False)
    parser = ["--supplementary", str(tmp_path), "--evaluation", str(tmp_path / "evaluation"), "--draws", "50"]
    saved, tool.DATASETS[tool.CLOSENESS] = tool.DATASETS[tool.CLOSENESS], ("imdb_cad",)
    try:
        tool.main([*parser, "--workers", "1", "--campaign", tool.CLOSENESS])
    finally:
        tool.DATASETS[tool.CLOSENESS] = saved
    found = pd.read_csv(tmp_path / "analysis" / tool.CLOSENESS / "strata.csv")
    rows = found[(found["contrast"] == "real - random, margin, closest") & (found["outcome"] == "accuracy")]
    rows = rows.set_index("band")
    assert rows.loc["positive shorter", "pairs"] == 12 and rows.loc["positive longer", "pairs"] == 28
    change = rows.loc["positive longer", "difference"] - rows.loc["positive shorter", "difference"]
    assert rows.loc["positive longer - positive shorter", "difference"] == pytest.approx(change)


def test_edit_types_count_words():
    assert halves.edit_types("a b c", "a x c") == {"replace": 1, "insert": 0, "delete": 0}
    assert halves.edit_types("a b", "a b c d") == {"replace": 0, "insert": 2, "delete": 0}
    assert halves.edit_types("a b c", "a") == {"replace": 0, "insert": 0, "delete": 2}


def test_halves_are_described_with_the_same_measures(tmp_path):
    for half, extra in (("closest", ""), ("farthest", " more words")):
        rows = [
            {
                "example_id": f"c:{pair}.{label}",
                "corpus": "c",
                "language": "en",
                "variety": "",
                "pair_id": f"c:{pair}",
                "group_id": f"c:g{pair}",
                "pair_type": "parallel",
                "text": f"text {'number ' * (pair % 3)}{'good' if label else 'bad'}{extra * label}",
                "label": label,
                "label_name": str(label),
                "split": split,
            }
            for split, pairs in (("train", range(6)), ("validation", range(6, 8)))
            for pair in pairs
            for label in (1, 0)
        ]
        for split in ("train", "validation"):
            chosen = [Example(**row) for row in rows if row["split"] == split]
            write_examples(chosen, tmp_path / f"c_{half}" / f"{split}.jsonl")
    composition, compared = halves.describe("c", False, tmp_path, lambda texts: np.eye(len(texts)) + 0.1)
    table = pd.DataFrame(composition).set_index("measure")
    assert table.loc["pairs"].tolist()[1:] == [6, 6]
    assert table.loc["share of pairs with a longer positive text"].tolist()[1:] == [0, 1]
    assert table.loc["ROC-AUC of length for the class", "farthest"] > 0.5
    assert pd.DataFrame(compared).set_index("measure").loc["length_difference", "standardized_difference"] < 0

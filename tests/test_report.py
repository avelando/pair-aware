import pandas as pd
import pytest

from pair_aware.analysis import report
from pair_aware.paths import OFFICIAL_DIR, REPORT_DIR, SUPPLEMENTARY_DIR

OFFICIAL, SUPPLEMENTARY = OFFICIAL_DIR / "analysis", SUPPLEMENTARY_DIR / "analysis"
published = pytest.mark.skipif(
    not (OFFICIAL / "primary.csv").is_file() or not (SUPPLEMENTARY / report.SEEDS / "primary.csv").is_file(),
    reason="requires the published analyses",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    output = tmp_path_factory.mktemp("report")
    report.build(OFFICIAL, SUPPLEMENTARY, output)
    return output


def read(output, name):
    return pd.read_csv(output / "tables" / f"{name}.csv", dtype={"fraction": str})


def test_wide_keeps_one_row_per_condition_and_pairs_mean_with_deviation():
    levels = pd.DataFrame(
        {
            "loss": ["ce", "ce", "margin"],
            "strategy": ["real"] * 3,
            "dataset": ["b", "a", "b"],
            "mean": [0.123456, 0.5, 0.75],
            "sd_over_seeds": [0.01, 0.02, 0.03],
        }
    )
    table = report.wide(levels, ["loss", "strategy"])
    assert list(table.columns) == ["loss", "strategy", "b_mean", "b_sd", "a_mean", "a_sd"]
    assert table["b_mean"].tolist() == [0.1235, 0.75]
    assert table["a_mean"].isna().tolist() == [False, True]


def test_points_converts_only_the_named_columns():
    frame = report.points(pd.DataFrame({"difference": [0.0123456], "p_value": [0.5]}), ["difference"])
    assert frame.iloc[0].tolist() == [1.2346, 0.5]


@published
def test_main_comparisons_repeat_the_planned_tests(built):
    table = read(built, "main_comparisons")
    primary = pd.read_csv(OFFICIAL / "primary.csv")
    joined = table.merge(primary, on=report.KEY, suffixes=("", "_source"), validate="one_to_one")
    assert len(joined) == len(table) == len(primary) == 40
    assert (joined["outcome"] == joined["outcome_source"]).all()
    assert (joined["difference"] - 100 * joined["difference_source"]).abs().max() < 1e-4
    repeated = table.dropna(subset=["outcome_ten_seeds"])
    assert len(repeated) == 32
    assert set(table["family"]) - set(repeated["family"]) == {"H5"}


@published
def test_full_data_table_matches_the_levels(built):
    table = read(built, "transformers_full_data").set_index(["loss", "strategy"])
    levels = report.read_levels(OFFICIAL / "levels.csv")
    chosen = levels[(levels["model"] == report.TRANSFORMER) & (levels["fraction"] == "100")]
    for dataset in report.INTERNAL:
        source = chosen[chosen["dataset"] == dataset].set_index(["loss", "strategy"])["mean"]
        assert (table.loc[source.index, f"{dataset}_mean"] - source).abs().max() < 1e-4


@published
def test_published_report_is_reproduced(built):
    made = {path.relative_to(built) for path in built.rglob("*.csv")}
    assert made == {path.relative_to(REPORT_DIR) for path in REPORT_DIR.rglob("*.csv")}
    assert all((built / name).read_bytes() == (REPORT_DIR / name).read_bytes() for name in made)


@published
def test_figures_are_drawn_from_the_published_data(built):
    pytest.importorskip("matplotlib")
    from pair_aware.analysis import figures

    first = {path.name: path.read_bytes() for path in figures.draw(built / "figures")}
    available = {path.stem for path in (built / "figures" / "data").glob("*.csv")}
    assert available <= set(figures.FIGURES)
    assert set(first) == {f"{name}.{kind}" for name in available for kind in figures.FORMATS}
    assert first == {path.name: path.read_bytes() for path in figures.draw(built / "figures")}

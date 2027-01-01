import argparse
from pathlib import Path

import pandas as pd

from pair_aware.analysis.contrasts import TRANSFORMER
from pair_aware.analysis.supplementary import EXTERNAL, FULL_UPDATES, INTERNAL, SCARCE, SEEDS, UPDATES, VARIANTS
from pair_aware.analysis.third_stage import CLOSENESS, HALVES, MATCHED, PAIRCFR, POOLED, PORTUGUESE
from pair_aware.analysis.third_stage import SHIFTED as DOMAINS
from pair_aware.paths import OFFICIAL_DIR, REPORT_DIR, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic

METRIC = "f1_macro"
POINTS = ["difference", "low_95", "high_95"]
KEY = ["family", "contrast", "dataset"]
VALUES = ["mean", "sd_over_seeds", "low_95", "high_95"]
CURVES = ("individual", "random", "real")
SHIFTED = ("imdb_contrast_edited", *EXTERNAL)
READERS = {
    "surface features only": ("random_forest", "all"),
    "TF-IDF logistic regression": ("tfidf_logreg", "individual"),
    "Transformer": (TRANSFORMER, "individual"),
}
DECIMALS = 4
THIRD = (PORTUGUESE, CLOSENESS, MATCHED, PAIRCFR)
DECISIONS = ["margin", "seeds", "p_value", "p_holm", "p_holm_campaign", "p_equivalence_holm", "outcome", "evidence"]


def points(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return frame.assign(**{name: (100 * frame[name]).round(DECIMALS) for name in columns})


def read_levels(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"fraction": str})
    return frame[(frame["metric"] == METRIC) & (frame["fraction"] != "area")]


def wide(levels: pd.DataFrame, index: list[str]) -> pd.DataFrame:
    table = levels.pivot(index=index, columns="dataset", values=["mean", "sd_over_seeds"])
    datasets = list(dict.fromkeys(levels["dataset"]))
    table = table[[(value, name) for name in datasets for value in ("mean", "sd_over_seeds")]].round(DECIMALS)
    table.columns = pd.Index([f"{name}_{kind}" for name in datasets for kind in ("mean", "sd")])
    return table.reset_index()


def comparisons(primary: pd.DataFrame, repeated: pd.DataFrame) -> pd.DataFrame:
    kept = [*KEY, *POINTS, "margin", "p_value", "p_holm", "p_equivalence_holm", "outcome"]
    first = points(primary, [*POINTS, "margin"])[[*kept, "evidence"]]
    ten = points(repeated[repeated["seed_set"] == "all ten"], POINTS)
    ten = ten[[*KEY, *POINTS, "p_holm", "p_equivalence_holm", "outcome"]]
    return first.merge(ten, on=KEY, how="left", suffixes=("", "_ten_seeds"), validate="one_to_one")


def tables(official: Path, supplementary: Path) -> dict[str, pd.DataFrame]:
    levels = read_levels(official / "levels.csv")
    internal = levels[levels["dataset"].isin((*INTERNAL, "imdb_contrast"))]
    neural, full = internal["model"] == TRANSFORMER, internal["fraction"] == "100"
    seeds = read_levels(supplementary / SEEDS / "levels.csv")
    scarce = read_levels(supplementary / SCARCE / "levels.csv")
    scarce = scarce[scarce["dataset"].isin(INTERNAL) & scarce["loss"].isin(("margin", "logistic"))]
    updates = read_levels(supplementary / UPDATES / "levels.csv")
    updates = updates[updates["dataset"].isin(INTERNAL) & updates["model"].str.endswith(FULL_UPDATES)]
    variants = read_levels(supplementary / VARIANTS / "levels.csv")
    model = variants["model"].str.split("@", expand=True)
    variants = variants.assign(model=model[0], dataset=model[1].fillna("fakebr"))
    shifted = pd.read_csv(supplementary / SEEDS / "contrasts.csv")
    shifted = shifted[shifted["dataset"].isin(SHIFTED) & shifted["metric"].isin((METRIC, "roc_auc"))]
    primary = pd.read_csv(official / "primary.csv")
    repeated = pd.read_csv(supplementary / SEEDS / "primary.csv")
    linear = pd.read_csv(official / "secondary.csv")
    linear = linear[linear["contrast"].str.match(r"pairwise_.* 100%$") & linear["dataset"].isin(INTERNAL)]
    linear = linear[linear["metric"] == METRIC]
    reduced = internal[neural & ~full & internal["dataset"].isin(INTERNAL)]
    reduced = pd.concat([reduced.assign(source="official"), scarce[scarce["fraction"] != "100"].assign(source=SCARCE)])
    return {
        "transformers_full_data": wide(internal[neural & full], ["loss", "strategy"]),
        "transformers_ten_seeds": wide(seeds[seeds["dataset"].isin(INTERNAL)], ["loss", "strategy"]),
        "transformers_reduced_data": wide(reduced, ["source", "loss", "strategy", "fraction"]),
        "transformers_equal_updates": wide(updates, ["loss", "strategy", "fraction"]),
        "traditional_models": wide(internal[~neural], ["model", "strategy", "fraction"]),
        "fakebr_variants": wide(variants, ["model", "strategy", "loss"]),
        "external_sets": wide(seeds[seeds["dataset"].isin(SHIFTED)], ["loss", "strategy"]),
        "main_comparisons": comparisons(primary, repeated),
        "linear_comparisons": points(linear, POINTS)[["dataset", "contrast", *POINTS, "seeds"]],
        "external_comparisons": points(shifted, POINTS)[["metric", *KEY, *POINTS, "seeds"]],
    }


def curve_rows(levels: pd.DataFrame, updates: pd.DataFrame) -> dict[str, pd.DataFrame]:
    chosen = levels[(levels["model"] == TRANSFORMER) & (levels["loss"] == "ce") & levels["dataset"].isin(INTERNAL)]
    curves = chosen[chosen["strategy"].isin(CURVES)]
    own = chosen[(chosen["strategy"] == "individual") & chosen["fraction"].isin(("10", "25", "100"))]
    more = updates[(updates["strategy"] == "individual") & (updates["loss"] == "ce")]
    more = more[more["dataset"].isin(INTERNAL) & more["model"].str.endswith(FULL_UPDATES)]
    more = pd.concat([more, own[own["fraction"] == "100"]])
    equal = pd.concat([own.assign(updates="own"), more.assign(updates="same as 100%")])
    return {
        "learning_curves": curves[["dataset", "strategy", "fraction", *VALUES]],
        "equal_updates": equal[["dataset", "updates", "fraction", *VALUES]],
    }


def reader_rows(levels: pd.DataFrame, controls: pd.DataFrame) -> pd.DataFrame:
    controls = controls[(controls["metric"] == METRIC) & (controls["view"] == "read_by_models")]
    parts = []
    for name, (model, detail) in READERS.items():
        if name.startswith("surface"):
            found = controls[(controls["model"] == model) & (controls["features"] == detail)]
            found = found.rename(columns={"corpus": "dataset"})
        else:
            found = levels[(levels["model"] == model) & (levels["strategy"] == detail) & (levels["fraction"] == "100")]
            found = found[found["loss"].isin(("ce", "none")) & found["dataset"].isin(INTERNAL)]
        parts.append(found.assign(reads=name)[["dataset", "reads", "mean", "low_95", "high_95"]])
    return pd.concat(parts)


def figure_data(official: Path, supplementary: Path, made: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    levels = read_levels(official / "levels.csv")
    updates = read_levels(supplementary / UPDATES / "levels.csv")
    main = made["main_comparisons"].query("family != 'H5'")
    renamed = {f"{name}_ten_seeds": name for name in (*POINTS, "outcome")}
    ten = main[[*KEY, "margin", *renamed]].rename(columns=renamed).assign(seeds="ten")
    effects = pd.concat([main[[*KEY, "margin", *POINTS, "outcome"]].assign(seeds="five"), ten])
    variants = read_levels(supplementary / VARIANTS / "levels.csv")
    variants = variants[variants["model"].str.startswith(TRANSFORMER) & (variants["loss"] == "ce")]
    text = variants["model"].str.split("@").str[1].fillna("fakebr")
    external = made["external_comparisons"]
    return {
        "main_comparisons": effects,
        **curve_rows(levels, updates),
        "linear_comparisons": made["linear_comparisons"],
        "surface_readers": reader_rows(levels, pd.read_csv(official / "surface_controls.csv")),
        "fakebr_variants": variants.assign(text=text)[["text", "strategy", *VALUES]],
        "external_comparisons": external[external["metric"] == METRIC],
    }


def read_third(supplementary: Path, campaign: str, kind: str) -> pd.DataFrame:
    frame = pd.read_csv(supplementary / campaign / f"{kind}.csv", dtype={"fraction": str})
    return frame.assign(campaign=campaign)


def third_tables(supplementary: Path) -> dict[str, pd.DataFrame]:
    planned = pd.concat([read_third(supplementary, name, "primary") for name in THIRD])
    tests = points(planned, [*POINTS, "margin"])
    domains = read_third(supplementary, PAIRCFR, "levels").query("metric == 'accuracy'")
    found = {"third_stage_tests": tests[["campaign", *KEY, "metric", *POINTS, *DECISIONS]]}
    found["paircfr_accuracy"] = wide(domains, ["loss", "strategy"])
    for name in (PORTUGUESE, CLOSENESS):
        levels = read_third(supplementary, name, "levels").query("metric == @METRIC")
        found[f"{name.split('_', 1)[1]}_levels"] = wide(levels, ["model", "strategy", "loss"])
    return found


def third_figures(supplementary: Path) -> dict[str, pd.DataFrame]:
    columns = ["dataset", "contrast", *POINTS]
    first = pd.concat([read_third(supplementary, PORTUGUESE, kind) for kind in ("primary", "contrasts")])
    first = first[(first["metric"] == METRIC) & first["family"].ne("C")]
    second = pd.concat([read_third(supplementary, CLOSENESS, kind) for kind in ("primary", "contrasts")])
    second = second[second["metric"] == METRIC]
    parts = second["contrast"].str.extract(rf"^(.*), ({'|'.join(HALVES)})$")
    second = second.assign(contrast=parts[0], half=parts[1]).dropna(subset="half")
    third = pd.concat([read_third(supplementary, PAIRCFR, kind) for kind in ("primary", "contrasts")])
    third = third[(third["metric"] == "accuracy") & third["dataset"].isin((POOLED, *DOMAINS))]
    return {
        "portuguese_pairs": points(first, [*POINTS, "margin"])[[*columns, "margin"]],
        "pair_closeness": points(second, POINTS)[[*columns, "half"]],
        "paircfr": points(third, POINTS)[columns],
    }


def build(official: Path, supplementary: Path, output: Path) -> None:
    made = tables(official, supplementary)
    drawn = figure_data(official, supplementary, made)
    if all((supplementary / name / "primary.csv").is_file() for name in THIRD):
        made, drawn = made | third_tables(supplementary), drawn | third_figures(supplementary)
    for folder, frames in (("tables", made), ("figures/data", drawn)):
        for name, frame in frames.items():
            content = frame.to_csv(index=False, na_rep="n/a", lineterminator="\n").encode()
            write_atomic(output / folder / f"{name}.csv", content)
            print(f"{folder}/{name}.csv: {len(frame)} rows")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.report")
    parser.add_argument("--official", type=Path, default=OFFICIAL_DIR / "analysis")
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR / "analysis")
    parser.add_argument("--output", type=Path, default=REPORT_DIR)
    options = parser.parse_args(arguments)
    build(options.official, options.supplementary, options.output)


if __name__ == "__main__":
    main()

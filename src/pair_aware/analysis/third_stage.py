import argparse
import json
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.compare import (
    DRAWS,
    MAIN_METRIC,
    contrast_row,
    correct_families,
    level_rows,
    read_groups,
)
from pair_aware.analysis.contrasts import FULL, LINEAR, PAIRED, Condition, Contrast, Pair, neural, primary
from pair_aware.analysis.inference import estimate, holm
from pair_aware.analysis.resampling import METRICS
from pair_aware.analysis.supplementary import joint_table, load, renamed
from pair_aware.analysis.table import Table, condition_of, matched
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR, PROJECT_ROOT, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic

PORTUGUESE, CLOSENESS, MATCHED, PAIRCFR = (
    "p1_portuguese_pairs",
    "p2_pair_closeness",
    "p2_matched_partner",
    "p3_paircfr",
)
LOSSES = ("ce", "margin", "contrastive")
SOURCES = ("puntuguese", "imdb_cad", "paradetox")
HALVES = ("closest", "farthest")
SHIFTED = ("amazon_reviews", "yelp_reviews", "twitter_sentiment", "movie_sentences")
DATASETS = {
    PORTUGUESE: ("multiblimp_pt", "porsimplessent", "museum_pt"),
    CLOSENESS: SOURCES,
    MATCHED: ("fakebr",),
    PAIRCFR: ("imdb_cad", "imdb_contrast", *SHIFTED),
}
CONFIRMATORY = ("multiblimp_pt", "porsimplessent")
MORE_SEEDS = "s3_more_seeds"
PAIR_METRIC = "pair_exact_match"
PRECISION = PROJECT_ROOT / "docs" / "selection" / "p1_precision.json"
POOLED = "mean of the external sets"
POOLED_METRICS = ("accuracy", "f1_macro", "roc_auc")
SPECIFIED = "specified before results"


def equivalence_margins(path: Path) -> dict[str, float | None]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return {name: document[name]["margin"] if document[name]["equivalence_tested"] else None for name in CONFIRMATORY}


def contrast(family: str, name: str, plus: Iterable[Pair], minus: Iterable[Pair] = ()) -> Contrast:
    return Contrast(family, name, tuple(plus), tuple(minus))


def between(family: str, first: Condition, second: Condition) -> Contrast:
    if first.loss == second.loss:
        name = f"{first.strategy} - {second.strategy}, {first.loss}"
    elif first.strategy == second.strategy:
        name = f"{first.loss} - {second.loss}, {first.strategy}"
    else:
        name = f"{first.strategy} {first.loss} - {second.strategy} {second.loss}"
    return contrast(family, name, [(first, second)])


def linear(family: str, model: str, strategy: str, other: str | None = None) -> Contrast:
    relational = Condition(LINEAR[model], strategy, "pairwise", FULL)
    if other is None:
        name, second = f"{relational.model} {strategy} - {model}", Condition(model, "individual", "none", FULL)
    else:
        name, second = f"{strategy} - {other}, {relational.model}", relational._replace(strategy=other)
    return contrast(family, name, [(relational, second)])


def gain_over_ce(loss: str) -> Contrast:
    return contrast(
        "secondary",
        f"(real - random, {loss}) - (real - random, ce)",
        [(neural("real", loss), neural("random", loss))],
        [(neural("real", "ce"), neural("random", "ce"))],
    )


def portuguese() -> tuple[list[Contrast], list[Contrast]]:
    main = [
        between("B", neural("balanced", "ce"), neural("individual", "ce")),
        between("O", neural("random", "ce"), neural("balanced", "ce")),
        between("K", neural("real", "margin"), neural("random", "margin")),
        between("U", neural("real", "margin"), neural("real", "ce")),
        between("T", neural("real", "margin"), neural("individual", "ce")),
        *(linear("LM", model, "real") for model in LINEAR),
        *(linear("LP", model, "real", "random") for model in LINEAR),
    ]
    return main, [between("C", neural("real", "margin"), neural("random", "margin"))]


def portuguese_secondary() -> list[Contrast]:
    def pair(first: str, second: str, loss: str) -> Contrast:
        return between("secondary", neural(first, loss), neural(second, loss))

    found = [pair(name, "individual", "ce") for name in PAIRED]
    found += [pair("real", "random", loss) for loss in ("ce", "contrastive")]
    found += [pair("real", "similarity", loss) for loss in LOSSES]
    found += [
        pair("dissimilarity", "random", "ce"),
        pair("balanced", "individual", "contrastive"),
        pair("random", "balanced", "contrastive"),
        pair("real", "individual", "contrastive"),
        between("secondary", neural("real", "contrastive"), neural("real", "ce")),
        *(gain_over_ce(loss) for loss in LOSSES[1:]),
    ]
    found += [linear("secondary", model, name) for model in LINEAR for name in PAIRED if name != "real"]
    found += [linear("secondary", model, "real", "similarity") for model in LINEAR]
    historical = [item for item in primary(LOSSES) if item.family not in ("H1", "H5")]
    return found + [contrast("secondary", f"{item.family}: {item.name}", item.plus) for item in historical]


def in_half(item: Contrast, half: str, family: str = "secondary") -> Contrast:
    def moved(pairs: Iterable[Pair]) -> list[Pair]:
        return [(renamed(first, f"@{half}"), renamed(second, f"@{half}")) for first, second in pairs]

    return contrast(family, f"{item.name}, {half}", moved(item.plus), moved(item.minus))


def across_halves(item: Contrast, family: str = "secondary") -> Contrast:
    near, far = (in_half(item, half).plus for half in HALVES)
    return contrast(family, f"({item.name}) on {HALVES[0]} - on {HALVES[1]}", near, far)


def closeness() -> tuple[list[Contrast], list[Contrast]]:
    correspondence = between("Q1", neural("real", "margin"), neural("random", "margin"))
    main = [*(in_half(correspondence, half, "Q1") for half in HALVES), across_halves(correspondence, "Q2")]
    simple = [
        between("secondary", neural("real", "ce"), neural("random", "ce")),
        between("secondary", neural("real", "ce"), neural("individual", "ce")),
        between("secondary", neural("random", "ce"), neural("individual", "ce")),
        between("secondary", neural("real", "margin"), neural("real", "ce")),
        between("secondary", neural("random", "margin"), neural("random", "ce")),
        between("secondary", neural("real", "margin"), neural("individual", "ce")),
    ]
    others = [in_half(item, half) for item in (*simple, gain_over_ce("margin")) for half in HALVES]
    others += [across_halves(item) for item in simple]
    conditions = [neural(name, "ce") for name in ("individual", "random", "real")]
    conditions += [neural(name, "margin") for name in ("random", "real")]
    others += [
        contrast(
            "secondary",
            f"{HALVES[0]} - {HALVES[1]}, {item.strategy} {item.loss}",
            [(renamed(item, f"@{HALVES[0]}"), renamed(item, f"@{HALVES[1]}"))],
        )
        for item in conditions
    ]
    return main, others


def matched_partner() -> tuple[list[Contrast], list[Contrast]]:
    main = [
        between("M", neural("real", "margin"), neural("matched", "margin")),
        *(linear("ML", model, "real", "matched") for model in LINEAR),
    ]
    others = [
        between("secondary", neural("matched", "margin"), neural("random", "margin")),
        between("secondary", neural("real", "margin"), neural("random", "margin")),
        between("secondary", neural("real", "ce"), neural("matched", "ce")),
        between("secondary", neural("matched", "ce"), neural("random", "ce")),
        between("secondary", neural("matched", "margin"), neural("matched", "ce")),
        *(linear("secondary", model, "matched", "random") for model in LINEAR),
        *(linear("secondary", model, "matched") for model in LINEAR),
    ]
    return main, others


def paircfr() -> tuple[list[Contrast], list[Contrast]]:
    def pair(family: str, first: str, second: str, loss: str) -> Contrast:
        return between(family, neural(first, loss), neural(second, loss))

    steps = (("balanced", "individual"), ("random", "balanced"), ("real", "random"))
    main = [
        pair("R", "real", "individual", "contrastive"),
        between("R", neural("real", "contrastive"), neural("real", "ce")),
        *(pair("D", first, second, "contrastive") for first, second in steps),
    ]
    others = [pair("secondary", first, second, "ce") for first, second in (*steps, ("real", "individual"))]
    others += [
        between("secondary", neural(name, "contrastive"), neural(name, "ce"))
        for name in ("individual", "balanced", "random")
    ]
    others += [
        gain_over_ce("contrastive"),
        contrast(
            "secondary",
            "(contrastive - ce, real) - (contrastive - ce, individual)",
            [(neural("real", "contrastive"), neural("real", "ce"))],
            [(neural("individual", "contrastive"), neural("individual", "ce"))],
        ),
    ]
    return main, others


BUILDERS = {CLOSENESS: closeness, MATCHED: matched_partner, PAIRCFR: paircfr}


def needed_by(contrasts: Iterable[Contrast]) -> set[Condition]:
    return set().union(*(item.conditions for item in contrasts))


def with_common_seeds(table: Table, item: Contrast) -> Table:
    repeated = [condition for condition in item.conditions if len(table.seeds[condition]) > 1]
    if len({table.seeds[condition] for condition in repeated}) < 2:
        return table
    common = set.intersection(*(set(table.seeds[condition]) for condition in repeated))
    reduced = Table(table.design)
    for condition in item.conditions:
        seeds = table.seeds[condition]
        kept = [index for index, seed in enumerate(seeds) if seed in common or condition not in repeated]
        reduced.values[condition] = {name: values[kept] for name, values in table.values[condition].items()}
        reduced.seeds[condition] = tuple(seeds[index] for index in kept)
        reduced.not_learning[condition] = table.not_learning[condition] & set(reduced.seeds[condition])
    return reduced


def rows_of(table: Table, dataset: str, contrasts: Iterable[Contrast], metrics: Iterable[str], **extra) -> list[dict]:
    evidence, margin = extra["evidence"], extra.get("margin")
    found = [
        contrast_row(with_common_seeds(table, item), dataset, item, metric, margin)
        for item in contrasts
        for metric in metrics
    ]
    return [{**row, "evidence": evidence} for row in found if row is not None]


def make_table(campaign: str, dataset: str, needed: set[Condition], options: argparse.Namespace) -> Table:
    root = options.supplementary / campaign / "runs"
    groups = read_groups(dataset, options.evaluation, options.supplementary / "analysis")
    if campaign == CLOSENESS:
        parts = [(f"@{half}", load(root, f"{dataset}_{half}")) for half in HALVES]
    elif campaign == MATCHED:
        earlier = [options.official, options.supplementary / MORE_SEEDS / "runs"]
        parts = [("", [run for folder in (root, *earlier) for run in load(folder, dataset)])]
    else:
        parts = [("", load(root, dataset))]
        needed = needed | {condition_of(run) for run in parts[0][1]}
    return joint_table(parts, groups, needed, options.draws, False)


def pooled_row(tables: list[Table], item: Contrast, metric: str, evidence: str) -> dict:
    parts = [matched(with_common_seeds(table, item), item, metric, set()) for table in tables]
    differences = np.mean([part[0] for part in parts], axis=0)
    resampled = np.mean([np.roll(part[1], position) for position, part in enumerate(parts)], axis=0)
    result = estimate(differences, resampled, min(table.design.group_count for table in tables))
    return {
        "dataset": POOLED,
        "family": item.family,
        "contrast": item.name,
        "metric": metric,
        "evidence": evidence,
        **result.record(),
    }


def analyse_portuguese(dataset: str, options: argparse.Namespace) -> dict[str, list[dict]]:
    main, consistency = portuguese()
    others = portuguese_secondary()
    table = make_table(PORTUGUESE, dataset, needed_by([*main, *others]), options)
    found = {"primary": [], "contrasts": [], "levels": level_rows(table, dataset)}
    if dataset not in CONFIRMATORY:
        found["contrasts"] = rows_of(table, dataset, [*main, *others], METRICS, evidence="secondary")
        return found
    margin = equivalence_margins(options.precision)[dataset]
    found["primary"] = [
        *rows_of(table, dataset, main, [MAIN_METRIC], evidence="confirmatory", margin=margin),
        *rows_of(table, dataset, consistency, [PAIR_METRIC], evidence="confirmatory"),
    ]
    remaining = [name for name in METRICS if name != MAIN_METRIC]
    found["contrasts"] = [
        row
        for row in rows_of(table, dataset, main, remaining, evidence="secondary")
        if (row["contrast"], row["metric"]) != (consistency[0].name, PAIR_METRIC)
    ]
    found["contrasts"] += rows_of(table, dataset, others, METRICS, evidence="secondary")
    return found


def analyse(task: tuple[str, str], options: argparse.Namespace) -> tuple[str, dict[str, list[dict]]]:
    campaign, dataset = task
    if campaign == PORTUGUESE:
        return campaign, analyse_portuguese(dataset, options)
    main, others = BUILDERS[campaign]()
    table = make_table(campaign, dataset, needed_by([*main, *others]), options)
    pooled_later = campaign == PAIRCFR
    return campaign, {
        "primary": [] if pooled_later else rows_of(table, dataset, main, [MAIN_METRIC], evidence=SPECIFIED),
        "contrasts": [
            *rows_of(
                table,
                dataset,
                main,
                [name for name in METRICS if pooled_later or name != MAIN_METRIC],
                evidence="secondary",
            ),
            *rows_of(table, dataset, others, METRICS, evidence="secondary"),
        ],
        "levels": level_rows(table, dataset),
    }


def pooled(options: argparse.Namespace) -> dict[str, list[dict]]:
    main, others = paircfr()
    needed = needed_by([*main, *others])
    tables = [make_table(PAIRCFR, dataset, needed, options) for dataset in SHIFTED]
    first, *rest = POOLED_METRICS
    return {
        "primary": [pooled_row(tables, item, first, SPECIFIED) for item in main],
        "contrasts": [
            *(pooled_row(tables, item, metric, "secondary") for item in main for metric in rest),
            *(pooled_row(tables, item, metric, "secondary") for item in others for metric in POOLED_METRICS),
        ],
        "levels": [],
    }


def correct_campaign(frame: pd.DataFrame) -> pd.DataFrame:
    return correct_families(frame).assign(p_holm_campaign=lambda table: holm(table["p_value"].to_numpy()))


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.third_stage")
    parser.add_argument("--campaign", choices=tuple(DATASETS), action="append")
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--official", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--precision", type=Path, default=PRECISION)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    campaigns = options.campaign or list(DATASETS)
    tasks = [(name, dataset) for name in campaigns for dataset in DATASETS[name]]
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(partial(analyse, options=options), tasks))
    if PAIRCFR in campaigns:
        parts.append((PAIRCFR, pooled(options)))
    for campaign in campaigns:
        for kind in ("primary", "contrasts", "levels"):
            frame = pd.DataFrame([row for name, found in parts if name == campaign for row in found[kind]])
            if kind == "primary":
                frame = correct_campaign(frame)
            path = options.supplementary / "analysis" / campaign / f"{kind}.csv"
            write_atomic(path, frame.to_csv(index=False, na_rep="n/a").encode())
            print(f"{campaign} {kind}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

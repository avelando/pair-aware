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
from pair_aware.analysis.contrasts import FULL, PAIRED, Condition, Contrast, Pair, linear_models, neural, primary
from pair_aware.analysis.inference import estimate
from pair_aware.analysis.resampling import METRICS
from pair_aware.analysis.supplementary import joint_table, load, renamed
from pair_aware.analysis.table import Table, condition_of, matched
from pair_aware.paths import EVALUATION_DIR, PROJECT_ROOT, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic

PORTUGUESE, CLOSENESS, PAIRCFR = "p1_portuguese_pairs", "p2_pair_closeness", "p3_paircfr"
LOSSES = ("ce", "margin", "contrastive")
SPLIT_LOSSES = ("ce", "margin")
SOURCES = ("puntuguese", "imdb_cad", "paradetox")
HALVES = ("closest", "farthest")
SHIFTED = ("amazon_reviews", "yelp_reviews", "twitter_sentiment", "movie_sentences")
DATASETS = {
    PORTUGUESE: ("multiblimp_pt", "porsimplessent", "museum_pt"),
    CLOSENESS: SOURCES,
    PAIRCFR: ("imdb_cad", "imdb_contrast", *SHIFTED),
}
CONFIRMATORY = ("multiblimp_pt", "porsimplessent")
LARGEST_MARGIN, ERROR_SHARE = 0.010, 0.10
SELECTION = PROJECT_ROOT / "docs" / "selection" / "p1_models.json"
POOLED = "mean of the external sets"


def equivalence_margins(selection: Path) -> dict[str, float]:
    document = json.loads(selection.read_text(encoding="utf-8"))
    chosen = {
        item["corpus"]: item["mean"]
        for item in document["settings"]
        if item["family"] == "ce" and item["model"] == document["models"][item["corpus"]]
    }
    return {name: round(min(LARGEST_MARGIN, ERROR_SHARE * (1 - chosen[name])), 4) for name in CONFIRMATORY}


def contrast(family: str, name: str, plus: Iterable[Pair], minus: Iterable[Pair] = ()) -> Contrast:
    return Contrast(family, name, tuple(plus), tuple(minus))


def portuguese() -> tuple[list[Contrast], list[Contrast]]:
    main = [item for item in primary(LOSSES) if item.family != "H5"]
    consistency = [
        contrast("C", item.name, item.plus) for item in main if item.family in ("H0", "H3a") and not item.minus
    ]
    return main, consistency


def portuguese_secondary() -> list[Contrast]:
    alone = neural("individual", "ce")
    found = [contrast("secondary", f"{name} - individual, ce", [(neural(name, "ce"), alone)]) for name in PAIRED]
    for loss in LOSSES:
        for other in ("random", "similarity"):
            sides = (neural("real", loss), neural(other, loss))
            found.append(contrast("secondary", f"real - {other}, {loss}", [sides]))
    found += [
        contrast("secondary", "dissimilarity - random, ce", [(neural("dissimilarity", "ce"), neural("random", "ce"))]),
        contrast(
            "secondary",
            "balanced - individual, contrastive",
            [(neural("balanced", "contrastive"), neural("individual", "contrastive"))],
        ),
    ]
    for loss in LOSSES[1:]:
        found.append(
            contrast(
                "secondary",
                f"(real - random, {loss}) - (real - random, ce)",
                [(neural("real", loss), neural("random", loss))],
                [(neural("real", "ce"), neural("random", "ce"))],
            )
        )
    return found + [item for item in linear_models() if all(side.fraction == FULL for side in item.conditions)]


def in_half(pairs: Iterable[Pair], half: str) -> list[Pair]:
    return [(renamed(first, f"@{half}"), renamed(second, f"@{half}")) for first, second in pairs]


def closeness() -> tuple[list[Contrast], list[Contrast]]:
    near, far = HALVES
    partner = [(neural("real", loss), neural("random", loss)) for loss in SPLIT_LOSSES]
    pairing = [(neural("real", "ce"), neural("individual", "ce"))]
    relational = [(neural(name, "margin"), neural(name, "ce")) for name in ("random", "real")]
    effects = {"real - random, ce and margin": partner, "real - individual, ce": pairing}
    main = [
        contrast(family, f"({name}) on {near} - on {far}", in_half(pairs, near), in_half(pairs, far))
        for family, (name, pairs) in zip(("Q1", "Q2"), effects.items())
    ]
    others = [
        contrast("secondary", f"{name}, {half}", in_half(pairs, half))
        for half in HALVES
        for name, pairs in {
            **effects,
            "real - random, ce": partner[:1],
            "real - random, margin": partner[1:],
            "margin - ce, random and real": relational,
        }.items()
    ]
    conditions = [neural(name, "ce") for name in ("individual", "random", "real")]
    conditions += [neural(name, "margin") for name in ("random", "real")]
    others += [
        contrast(
            "secondary",
            f"{near} - {far}, {item.strategy} {item.loss}",
            [(renamed(item, f"@{near}"), renamed(item, f"@{far}"))],
        )
        for item in conditions
    ]
    return main, others


def paircfr() -> tuple[list[Contrast], list[Contrast]]:
    def pair(first: str, second: str, loss: str) -> list[Pair]:
        return [(neural(first, loss), neural(second, loss))]

    main = [
        contrast("R", "real - individual, contrastive", pair("real", "individual", "contrastive")),
        contrast("R", "real - random, contrastive", pair("real", "random", "contrastive")),
        contrast("R", "contrastive - ce, real", [(neural("real", "contrastive"), neural("real", "ce"))]),
    ]
    others = [
        contrast("secondary", f"{first} - {second}, {loss}", pair(first, second, loss))
        for loss in ("ce", "contrastive")
        for first, second in (
            ("balanced", "individual"),
            ("random", "individual"),
            ("random", "balanced"),
            ("real", "individual"),
            ("real", "random"),
        )
        if (first, second, loss) not in (("real", "individual", "contrastive"), ("real", "random", "contrastive"))
    ]
    others += [
        contrast("secondary", f"contrastive - ce, {name}", [(neural(name, "contrastive"), neural(name, "ce"))])
        for name in ("individual", "balanced", "random")
    ]
    others.append(
        contrast(
            "secondary",
            "(contrastive - ce, real) - (contrastive - ce, individual)",
            [(neural("real", "contrastive"), neural("real", "ce"))],
            [(neural("individual", "contrastive"), neural("individual", "ce"))],
        )
    )
    return main, others


def needed_by(contrasts: Iterable[Contrast]) -> set[Condition]:
    return set().union(*(item.conditions for item in contrasts))


def rows_of(table: Table, dataset: str, contrasts: Iterable[Contrast], metrics: Iterable[str], **extra) -> list[dict]:
    evidence, margin = extra["evidence"], extra.get("margin")
    found = [contrast_row(table, dataset, item, metric, margin) for item in contrasts for metric in metrics]
    return [{**row, "evidence": evidence} for row in found if row is not None]


def make_table(campaign: str, dataset: str, needed: set[Condition], options: argparse.Namespace) -> Table:
    root = options.supplementary / campaign / "runs"
    groups = read_groups(dataset, options.evaluation, options.supplementary / "analysis")
    if campaign == CLOSENESS:
        parts = [(f"@{half}", load(root, f"{dataset}_{half}")) for half in HALVES]
    else:
        parts = [("", load(root, dataset))]
        needed = needed | {condition_of(run) for run in parts[0][1]}
    return joint_table(parts, groups, needed, options.draws, False)


def pooled_row(tables: list[Table], item: Contrast, metric: str, evidence: str) -> dict:
    parts = [matched(table, item, metric, set()) for table in tables]
    differences, resampled = (np.mean([part[index] for part in parts], axis=0) for index in (0, 1))
    result = estimate(differences, resampled, min(table.design.group_count for table in tables))
    return {
        "dataset": POOLED,
        "family": item.family,
        "contrast": item.name,
        "metric": metric,
        "evidence": evidence,
        **result.record(),
    }


def analyse(task: tuple[str, str], options: argparse.Namespace) -> tuple[str, dict[str, list[dict]]]:
    campaign, dataset = task
    if campaign == PORTUGUESE:
        main, consistency = portuguese()
        others = portuguese_secondary()
        table = make_table(campaign, dataset, needed_by([*main, *others]), options)
        found = {"primary": [], "contrasts": [], "levels": level_rows(table, dataset)}
        chosen = [*main, *others]
        if dataset in CONFIRMATORY:
            margin = equivalence_margins(options.selection)[dataset]
            found["primary"] = [
                *rows_of(table, dataset, main, [MAIN_METRIC], evidence="confirmatory", margin=margin),
                *rows_of(table, dataset, consistency, ["pair_exact_match"], evidence="confirmatory"),
            ]
            found["contrasts"] = rows_of(
                table, dataset, main, [name for name in METRICS if name != MAIN_METRIC], evidence="secondary"
            )
            chosen = others
        found["contrasts"] += rows_of(table, dataset, chosen, METRICS, evidence="secondary")
        return campaign, found
    main, others = closeness() if campaign == CLOSENESS else paircfr()
    table = make_table(campaign, dataset, needed_by([*main, *others]), options)
    found = {"primary": [], "contrasts": [], "levels": level_rows(table, dataset)}
    if campaign == CLOSENESS:
        found["primary"] = rows_of(table, dataset, main, [MAIN_METRIC], evidence="specified before results")
        others = [*main, *others]
    else:
        others = [*main, *others]
    found["contrasts"] = rows_of(table, dataset, others, METRICS, evidence="secondary")
    return campaign, found


def pooled(options: argparse.Namespace) -> dict[str, list[dict]]:
    main, others = paircfr()
    needed = needed_by([*main, *others])
    tables = [make_table(PAIRCFR, dataset, needed, options) for dataset in SHIFTED]
    rows = [pooled_row(tables, item, "accuracy", "specified before results") for item in main]
    secondary = [pooled_row(tables, item, "accuracy", "secondary") for item in others]
    return {"primary": rows, "contrasts": secondary, "levels": []}


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.third_stage")
    parser.add_argument("--campaign", choices=tuple(DATASETS), action="append")
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--selection", type=Path, default=SELECTION)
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
                frame = correct_families(frame)
            path = options.supplementary / "analysis" / campaign / f"{kind}.csv"
            write_atomic(path, frame.to_csv(index=False, na_rep="n/a").encode())
            print(f"{campaign} {kind}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

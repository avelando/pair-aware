import argparse
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from pair_aware.analysis.compare import (
    DRAWS,
    MAIN_METRIC,
    MARGINS,
    SEED,
    SUBSETS,
    contrast_row,
    correct_families,
    level_rows,
    read_groups,
)
from pair_aware.analysis.contrasts import FULL, LINEAR, REDUCED, TRANSFORMER, Condition, Contrast, Pair, neural, primary
from pair_aware.analysis.resampling import METRICS, build_design
from pair_aware.analysis.table import Table, build_table, condition_of
from pair_aware.paths import EVALUATION_DIR, OFFICIAL_DIR, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.loader import Run, load_runs

SCARCE, VARIANTS, SEEDS, UPDATES = (
    "s1_scarce_ranking",
    "s2_fakebr_neutralized",
    "s3_more_seeds",
    "s4_equal_updates",
)
INTERNAL = tuple(MARGINS)
WITH_CONTRAST = (*INTERNAL, "imdb_contrast", *SUBSETS)
VARIANT_NAMES = ("fakebr_neutralized", "fakebr_unpunctuated")
EXTERNAL = ("amazon_polarity", "civil_comments")
DATASETS = {
    SCARCE: WITH_CONTRAST,
    VARIANTS: ("fakebr",),
    SEEDS: (*WITH_CONTRAST, *EXTERNAL),
    UPDATES: WITH_CONTRAST,
}
PARTNERS = ("random", "real")
RANKING = ("margin", "logistic")
FULL_UPDATES = "_full_updates"
SHORT = (10, 25)
Part = tuple[str, list[Run]]


def renamed(condition: Condition, suffix: str) -> Condition:
    return condition._replace(model=condition.model + suffix)


def contrast(name: str, plus: Iterable[Pair], minus: Iterable[Pair] = ()) -> Contrast:
    return Contrast("supplementary", name, tuple(plus), tuple(minus))


def scarce_ranking() -> list[Contrast]:
    found = []
    for loss in RANKING:

        def gain(fraction: int, loss: str = loss) -> list[Pair]:
            return [(neural(name, loss, fraction), neural(name, "ce", fraction)) for name in PARTNERS]

        for fraction in REDUCED:
            alone = neural("individual", "ce", fraction)
            sides = (neural("real", loss, fraction), neural("random", loss, fraction))
            found += [
                contrast(f"{loss} - ce, random and real, {fraction}%", gain(fraction)),
                contrast(
                    f"{loss}, random and real - individual ce, {fraction}%",
                    [(neural(name, loss, fraction), alone) for name in PARTNERS],
                ),
                contrast(f"real - random, {loss}, {fraction}%", [sides]),
                contrast(f"({loss} - ce, random and real) at {fraction}% - at 100%", gain(fraction), gain(FULL)),
            ]
    return found


def variant_conditions() -> list[Condition]:
    return [*(neural(name, "ce") for name in ("individual", "balanced", *PARTNERS)), neural("real", "margin")]


def text_variants() -> list[Contrast]:
    found = []
    effect = [(neural(name, "ce"), neural("individual", "ce")) for name in PARTNERS]
    linear = [
        (Condition(relational, name, "pairwise", FULL), Condition(individual, "individual", "none", FULL))
        for individual, relational in LINEAR.items()
        for name in ("random", "similarity", "real")
    ]
    inside = {
        "balanced - individual, ce": [(neural("balanced", "ce"), neural("individual", "ce"))],
        "random and real - balanced, ce": [(neural(name, "ce"), neural("balanced", "ce")) for name in PARTNERS],
        "random and real - individual, ce": effect,
        "real - random, ce": [(neural("real", "ce"), neural("random", "ce"))],
        "margin - ce, real": [(neural("real", "margin"), neural("real", "ce"))],
        **{f"{first.model} {first.strategy} - {second.model}": [(first, second)] for first, second in linear},
    }
    single = [*variant_conditions(), *dict.fromkeys(item for pair in linear for item in pair)]
    for variant in VARIANT_NAMES:
        suffix = f"@{variant}"
        moved = {
            name: [(renamed(first, suffix), renamed(second, suffix)) for first, second in pairs]
            for name, pairs in inside.items()
        }
        found += [contrast(f"{name}, {variant}", pairs) for name, pairs in moved.items()]
        found += [contrast(f"{variant} - fakebr, {label(item)}", [(renamed(item, suffix), item)]) for item in single]
        name = "random and real - individual, ce"
        found.append(contrast(f"({name}) on {variant} - on fakebr", moved[name], effect))
    milder, stronger = VARIANT_NAMES
    found += [
        contrast(
            f"{stronger} - {milder}, {label(item)}", [(renamed(item, f"@{stronger}"), renamed(item, f"@{milder}"))]
        )
        for item in single
    ]
    return found


def label(condition: Condition) -> str:
    if condition.model == TRANSFORMER:
        return f"{condition.strategy} {condition.loss}"
    return f"{condition.model} {condition.strategy}"


def equal_updates() -> list[Contrast]:
    found = []
    for fraction in SHORT:
        own = {
            "individual ce": neural("individual", "ce", fraction),
            "balanced ce": neural("balanced", "ce", fraction),
            "real ce": neural("real", "ce", fraction),
            "real margin": neural("real", "margin", fraction),
        }
        more = {name: renamed(item, FULL_UPDATES) for name, item in own.items()}
        for name, item in own.items():
            found += [
                contrast(f"updates of 100% - own updates, {name}, {fraction}%", [(more[name], item)]),
                contrast(
                    f"{fraction}% - 100% of the data, same updates, {name}",
                    [(more[name], item._replace(fraction=FULL))],
                ),
            ]
        for first, second in (
            ("balanced ce", "individual ce"),
            ("real ce", "individual ce"),
            ("real ce", "balanced ce"),
            ("real margin", "real ce"),
        ):
            pair, before = [(more[first], more[second])], [(own[first], own[second])]
            found += [
                contrast(f"{first} - {second}, updates of 100%, {fraction}%", pair),
                contrast(f"({first} - {second}) with updates of 100% - with own updates, {fraction}%", pair, before),
            ]
    return found


def main_contrasts() -> list[Contrast]:
    return [item for item in primary() if item.family != "H5"]


def contrasts_of(campaign: str) -> list[Contrast]:
    builders = {SCARCE: scarce_ranking, VARIANTS: text_variants, SEEDS: main_contrasts, UPDATES: equal_updates}
    return builders[campaign]()


def load(root: Path, corpus: str) -> list[Run]:
    runs, incomplete = load_runs(root, corpus)
    if incomplete or not runs:
        raise ValueError(f"Missing or incomplete runs of {corpus} in {root}: {incomplete[:3]}")
    return runs


def parts_of(campaign: str, corpus: str, official: Path, supplementary: Path) -> list[Part]:
    own = supplementary / campaign / "runs"
    if campaign == VARIANTS:
        return [("", load(official, corpus)), *((f"@{name}", load(own, name)) for name in VARIANT_NAMES)]
    if corpus in EXTERNAL:
        return [("", load(own, corpus))]
    if campaign == UPDATES:
        scarce = load(supplementary / SCARCE / "runs", corpus)
        return [("", [*load(official, corpus), *scarce]), (FULL_UPDATES, load(own, corpus))]
    return [("", [*load(official, corpus), *load(own, corpus)])]


def joint_table(parts: list[Part], groups: pd.Series, needed: set[Condition], draws: int, keep: bool) -> Table:
    design = build_design(groups, draws, SEED)
    joint = Table(design)
    for suffix, runs in parts:
        chosen = [run for run in runs if renamed(condition_of(run), suffix) in needed]
        table = build_table(chosen, design, groups.index if keep else None)
        for name in ("values", "counts", "seeds", "not_learning"):
            found = getattr(joint, name)
            found |= {renamed(condition, suffix): value for condition, value in getattr(table, name).items()}
    missing = sorted(needed - joint.values.keys())
    if missing:
        raise ValueError(f"{len(missing)} conditions are missing, for example {missing[0]}")
    return joint


def rows_of(table: Table, dataset: str, contrasts: list[Contrast], metrics: Iterable[str], **extra: object) -> list:
    margin = MARGINS.get(dataset) if "seed_set" in extra else None
    rows = [
        contrast_row(table, dataset, item, metric, margin if metric == MAIN_METRIC else None)
        for item in contrasts
        for metric in metrics
    ]
    return [{**extra, **row, "evidence": "supplementary"} for row in rows if row is not None]


def new_seeds(parts: list[Part], supplementary: Path) -> list[Part]:
    return [(suffix, [run for run in runs if run.path.is_relative_to(supplementary)]) for suffix, runs in parts]


def analyse(task: tuple[str, str], official: Path, supplementary: Path, evaluation: Path, draws: int) -> dict:
    campaign, dataset = task
    suffix = SUBSETS.get(dataset)
    corpus = "imdb_contrast" if suffix else dataset
    groups = read_groups(corpus, evaluation, supplementary / "analysis")
    if suffix:
        groups = groups[groups.index.str.endswith(suffix)]
    contrasts = contrasts_of(campaign)
    needed = set().union(*(item.conditions for item in contrasts))
    parts = parts_of(campaign, corpus, official, supplementary)
    table = joint_table(parts, groups, needed, draws, bool(suffix))
    found = {"contrasts": [], "primary": [], "levels": level_rows(table, dataset)}
    if campaign != SEEDS or dataset not in INTERNAL:
        found["contrasts"] = rows_of(table, dataset, contrasts, METRICS)
        return found
    repeated = joint_table(new_seeds(parts, supplementary), groups, needed, draws, False)
    for name, chosen in (("all ten", table), ("five new", repeated)):
        found["primary"] += rows_of(chosen, dataset, contrasts, (MAIN_METRIC,), seed_set=name)
    others = [metric for metric in METRICS if metric != MAIN_METRIC]
    found["contrasts"] = rows_of(table, dataset, contrasts, others)
    return found


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.supplementary")
    parser.add_argument("--campaign", choices=tuple(DATASETS), action="append")
    parser.add_argument("--official", type=Path, default=OFFICIAL_DIR / "runs")
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    tasks = [(name, dataset) for name in options.campaign or DATASETS for dataset in DATASETS[name]]
    work = partial(
        analyse,
        official=options.official,
        supplementary=options.supplementary,
        evaluation=options.evaluation,
        draws=options.draws,
    )
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(work, tasks))
    for campaign in dict.fromkeys(name for name, _ in tasks):
        chosen = [part for (name, _), part in zip(tasks, parts) if name == campaign]
        for kind in ("contrasts", "primary", "levels"):
            frame = pd.DataFrame([row for part in chosen for row in part[kind]])
            if frame.empty:
                continue
            if kind == "primary":
                frame = pd.concat([correct_families(rows) for _, rows in frame.groupby("seed_set", sort=False)])
            path = options.supplementary / "analysis" / campaign / f"{kind}.csv"
            write_atomic(path, frame.to_csv(index=False, na_rep="n/a").encode())
            print(f"{campaign} {kind}: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

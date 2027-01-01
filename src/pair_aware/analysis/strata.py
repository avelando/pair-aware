import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from pair_aware.analysis.behaviour import Bands, band_rows, measure
from pair_aware.analysis.compare import DRAWS, SEED, read_groups
from pair_aware.analysis.contrasts import TRANSFORMER, Condition, Contrast
from pair_aware.analysis.pair_values import words
from pair_aware.analysis.resampling import build_design
from pair_aware.analysis.supplementary import load, renamed
from pair_aware.analysis.table import group_runs
from pair_aware.analysis.third_stage import (
    CLOSENESS,
    HALVES,
    PORTUGUESE,
    SOURCES,
    closeness,
    portuguese,
    portuguese_secondary,
)
from pair_aware.data.storage import read_examples
from pair_aware.paths import DEVELOPMENT_DIR, EVALUATION_DIR, RAW_DIR, SUPPLEMENTARY_DIR
from pair_aware.results.atomic import write_atomic
from pair_aware.results.loader import Run
from pair_aware.schema import NEGATIVE, POSITIVE

ACCEPTABILITY = "multiblimp_pt"
LENGTH_CUE = ("positive shorter", "same length", "positive longer")
PHENOMENA = ("SV-#", "SV-P", "SV-G", "SP-#", "SP-G")
WRONG_FORM = ("new", "seen in training")
ORDERS = {"length_cue": LENGTH_CUE, "phenomenon": PHENOMENA, "wrong_form": WRONG_FORM}
DATASETS = {PORTUGUESE: (ACCEPTABILITY, "porsimplessent"), CLOSENESS: SOURCES}


def length_cue(frame: pd.DataFrame) -> pd.Series:
    sizes = frame["text"].map(lambda text: len(words(text)))
    table = pd.DataFrame({"pair_id": frame["pair_id"], "label": frame["label"], "size": sizes})
    wide = table.pivot(index="pair_id", columns="label", values="size")
    signs = np.sign(wide[POSITIVE] - wide[NEGATIVE]).astype(int)
    return signs.map(dict(zip((-1, 0, 1), LENGTH_CUE)))


def agreement_strata(pairs: pd.Index, training: set[str], source: Path) -> pd.DataFrame:
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", strict=True))
    table = pd.DataFrame(
        {
            "phenomenon": [row["phenomenon"] for row in rows],
            "form": [row["swap_head"].casefold() for row in rows],
        },
        index=[f"{ACCEPTABILITY}:{number}" for number in range(1, len(rows) + 1)],
    )
    known = set(table.loc[table.index.isin(training), "form"])
    chosen = table.loc[pairs]
    return pd.DataFrame(
        {"phenomenon": chosen["phenomenon"], "wrong_form": np.where(chosen["form"].isin(known), *WRONG_FORM[::-1])},
        index=pairs,
    )


def read_strata(dataset: str, options: argparse.Namespace) -> pd.DataFrame:
    stored = options.supplementary / "analysis" / "strata" / f"{dataset}.csv"
    if not stored.is_file():
        test = read_examples(options.evaluation / dataset / "test.jsonl")
        frame = length_cue(test).rename("length_cue").to_frame()
        if dataset == ACCEPTABILITY:
            training = set(read_examples(options.development / dataset / "train.jsonl")["pair_id"])
            source = options.raw / dataset / "data.tsv"
            frame = frame.join(agreement_strata(frame.index, training, source))
        write_atomic(stored, frame.rename_axis("pair_id").reset_index().to_csv(index=False).encode())
    return pd.read_csv(stored, dtype=str).set_index("pair_id")


def contrasts_of(campaign: str) -> list[Contrast]:
    if campaign == PORTUGUESE:
        found = [*portuguese()[0], *portuguese_secondary()]
    else:
        main, others = closeness()
        found = [item for item in [*main, *others] if "@" in next(iter(item.conditions)).model]
    return [
        item
        for item in found
        if not item.minus and all(side.model.split("@")[0] == TRANSFORMER for side in item.conditions)
    ]


def runs_of(campaign: str, dataset: str, root: Path) -> dict[Condition, list[Run]]:
    if campaign == PORTUGUESE:
        return group_runs([run for run in load(root, dataset) if run.config["baseline"] is None])
    return {
        renamed(condition, f"@{half}"): members
        for half in HALVES
        for condition, members in group_runs(load(root, f"{dataset}_{half}")).items()
    }


def analyse(task: tuple[str, str], options: argparse.Namespace) -> list[dict]:
    campaign, dataset = task
    strata = read_strata(dataset, options)
    runs = runs_of(campaign, dataset, options.supplementary / campaign / "runs")
    groups = read_groups(dataset, options.evaluation, options.supplementary / "analysis")
    design = build_design(groups, options.draws, SEED)
    predictions = next(iter(runs.values()))[0].predictions.drop_duplicates("pair_id").set_index("pair_id")
    codes = predictions["example_id"].map(pd.Series(design.groups, index=design.example_ids)).loc[strata.index]
    bands: Bands = {name: (strata[name].to_numpy(), order) for name, order in ORDERS.items() if name in strata}
    rows = band_rows(measure(runs, strata.index), contrasts_of(campaign), bands, codes.to_numpy(), design)
    return [{"dataset": dataset, **row, "evidence": "sensitivity"} for row in rows]


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.strata")
    parser.add_argument("--campaign", choices=tuple(DATASETS), action="append")
    parser.add_argument("--supplementary", type=Path, default=SUPPLEMENTARY_DIR)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT_DIR)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(arguments)
    campaigns = options.campaign or list(DATASETS)
    tasks = [(name, dataset) for name in campaigns for dataset in DATASETS[name]]
    with ProcessPoolExecutor(options.workers) as pool:
        parts = list(pool.map(partial(analyse, options=options), tasks))
    for campaign in campaigns:
        frame = pd.DataFrame([row for (name, _), part in zip(tasks, parts) if name == campaign for row in part])
        path = options.supplementary / "analysis" / campaign / "strata.csv"
        write_atomic(path, frame.to_csv(index=False, na_rep="n/a").encode())
        print(f"{campaign} strata: {len(frame)} rows", flush=True)


if __name__ == "__main__":
    main()

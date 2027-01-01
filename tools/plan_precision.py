import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from math import sqrt

import numpy as np
from scipy import stats

from pair_aware.analysis.compare import read_groups
from pair_aware.analysis.inference import estimate, satterthwaite
from pair_aware.analysis.resampling import build_design, macro_f1, run_metrics
from pair_aware.paths import EVALUATION_DIR, EXPLORATORY_DIR, PROJECT_ROOT
from pair_aware.results.loader import Run, load_runs
from pair_aware.schema import load_development

SELECTION = PROJECT_ROOT / "docs" / "selection"
CORPORA = ("multiblimp_pt", "porsimplessent")
SEEDS, DRAWS, SEED = 10, 1000, 20270101
LARGEST_MARGIN, ERROR_SHARE = 0.010, 0.10
POWER = 0.80
REPORTED_EFFECT = 0.51
EXTERNAL_GROUPS = 6000
EXTERNAL_ERROR = 0.08
SEED_SPREADS = {"most favourable": 0.65, "central": 0.87, "least favourable": 1.18}
SEED_COUNTS = (10, 20, 30)
SCENARIOS = tuple(product((0.0, 0.3, 0.6), (0.3, 0.8)))
SIMULATIONS = 1500
TRUE_SHIFT = 0.35


def half_width(training: float, evaluation: float, seeds: int, groups: int, level: float) -> float:
    degrees = satterthwaite(training / seeds, evaluation, seeds, groups)
    return float(stats.t.ppf(level, degrees) * sqrt(training / seeds + evaluation))


def detectable(training: float, evaluation: float, seeds: int, groups: int) -> float:
    return half_width(training, evaluation, seeds, groups, 0.975) + half_width(
        training, evaluation, seeds, groups, POWER
    )


def power(effect: float, spread: float, error: float, seeds: int, groups: int) -> float:
    training, evaluation = spread**2 / seeds, error**2
    degrees = satterthwaite(training, evaluation, seeds, groups)
    limit, shift = stats.t.ppf(0.975, degrees), effect / sqrt(training + evaluation)
    return float(stats.nct.sf(limit, degrees, shift) + stats.nct.cdf(-limit, degrees, shift))


def validation_runs(corpus: str, names: list[str], model: str) -> dict[tuple, dict[int, Run]]:
    found: dict[tuple, dict[int, Run]] = defaultdict(dict)
    for name in names:
        runs, incomplete = load_runs(EXPLORATORY_DIR / name, corpus)
        if incomplete:
            raise SystemExit(f"Incomplete runs in {name}")
        for run in runs:
            if run.identity["model"] == model:
                key = (name, run.identity["strategy"], run.identity["loss"], run.identity["configuration"])
                found[key][run.identity["seed"]] = run
    return found


def observed_components(corpus: str, names: list[str], model: str, rate: float) -> dict:
    by_condition = {
        key: runs
        for key, runs in validation_runs(corpus, names, model).items()
        if all(run.config["settings"]["learning_rate"] == rate for run in runs.values())
    }
    frame = next(iter(next(iter(by_condition.values())).values())).predictions
    groups = load_development(corpus)[1].set_index("example_id")["group_id"].loc[frame["example_id"]]
    design = build_design(groups, DRAWS, SEED)
    scores = {
        key: {seed: run_metrics(run.predictions, design, None)["f1_macro"] for seed, run in runs.items()}
        for key, runs in by_condition.items()
    }
    training, evaluation = [], []
    for first, second in combinations(sorted(scores), 2):
        seeds = sorted(scores[first].keys() & scores[second].keys())
        if len(seeds) < 2 or first[1:3] == second[1:3]:
            continue
        difference = np.stack([scores[first][seed] - scores[second][seed] for seed in seeds])
        training.append(difference[:, 0].var(ddof=1))
        evaluation.append(difference[:, 1:].mean(axis=0).var(ddof=1))
    return {
        "conditions": len(scores),
        "compared": len(training),
        "groups": design.group_count,
        "training_variance": [float(np.quantile(training, level)) for level in (0.5, 0.75)],
        "evaluation_variance": [float(np.quantile(evaluation, level)) for level in (0.5, 0.75)],
    }


def portuguese_precision(names: dict[str, list[str]]) -> dict:
    document = json.loads((SELECTION / "p1_models.json").read_text())
    found = {}
    for corpus in CORPORA:
        model = document["models"][corpus]
        setting = next(row for row in document["settings"] if (row["corpus"], row["model"]) == (corpus, model))
        alone = setting["conditions"]["individual ce"]
        observed = observed_components(corpus, names[corpus], model, setting["values"]["learning_rate"])
        groups = read_groups(corpus, EVALUATION_DIR, PROJECT_ROOT / "results" / "supplementary" / "analysis").nunique()
        share = observed["groups"] / groups
        cases = [
            (training, evaluation * share)
            for training, evaluation in zip(observed["training_variance"], observed["evaluation_variance"])
        ]
        margin = round(min(LARGEST_MARGIN, ERROR_SHARE * (1 - alone)), 4)
        narrow = half_width(*cases[0], SEEDS, groups, 0.95)
        found[corpus] = {
            "margin": margin,
            "validation_f1_individual_ce": alone,
            "validation_groups": observed["groups"],
            "test_groups": int(groups),
            "compared_pairs_of_conditions": observed["compared"],
            "half_width_90": narrow,
            "half_width_95": half_width(*cases[0], SEEDS, groups, 0.975),
            "half_width_95_upper_quartile": half_width(*cases[1], SEEDS, groups, 0.975),
            "detectable_difference": detectable(*cases[0], SEEDS, groups),
            "equivalence_tested": bool(narrow < margin),
        }
    return found


def simulate(task: tuple[str, np.ndarray, float, float, float]) -> dict:
    corpus, sizes, interaction, between, shift = task
    generator = np.random.default_rng([SEED, int(100 * interaction), int(100 * between), int(100 * shift)])
    groups = np.repeat(np.arange(len(sizes)), sizes)
    count = len(sizes)
    weights = np.vstack(
        [np.ones((1, count)), generator.multinomial(count, np.full(count, 1 / count), size=DRAWS)]
    ).astype(float)
    base = {"multiblimp_pt": 2.9, "porsimplessent": 1.1}[corpus]

    def draw() -> np.ndarray:
        level = base + generator.normal(0, between, count)[groups] + generator.normal(0, 0.9, len(groups))
        effect = shift + generator.normal(0, interaction, count)[groups]
        sides = level + generator.normal(0, 0.9, (2, len(groups)))
        scores = np.empty((2, SEEDS, count, 4))
        for condition, sign in enumerate((0.5, -0.5)):
            bias = generator.normal(0, 0.15, (SEEDS, 1))
            kept = [
                sides[side] + sign * effect + (1 - 2 * side) * bias + generator.normal(0, 0.5, (SEEDS, len(groups))) > 0
                for side in (0, 1)
            ]
            right = [np.stack([np.bincount(groups, weights=row, minlength=count) for row in side]) for side in kept]
            scores[condition] = np.stack([right[1], sizes - right[1], sizes - right[0], right[0]], axis=-1)
        return scores

    estimates = []
    for _ in range(SIMULATIONS):
        totals = np.einsum("wg,csgk->cswk", weights, draw())
        difference = macro_f1(totals[0]) - macro_f1(totals[1])
        estimates.append(estimate(difference[:, 0], difference[:, 1:].mean(axis=0), count))
    truth = 0.0 if shift == 0 else float(np.mean([item.difference for item in estimates]))
    covered = np.mean([item.low_95 <= truth <= item.high_95 for item in estimates])
    return {
        "corpus": corpus,
        "groups": count,
        "group_by_condition_sd": interaction,
        "group_sd": between,
        "true_difference": truth,
        "coverage": float(covered),
        "rejected": float(np.mean([item.p_value < 0.05 for item in estimates])),
        "half_width_95": float(np.median([item.high_95 - item.difference for item in estimates])),
    }


def coverage(workers: int) -> list[dict]:
    folder = PROJECT_ROOT / "results" / "supplementary" / "analysis"
    tasks = []
    for corpus in CORPORA:
        groups = read_groups(corpus, EVALUATION_DIR, folder)
        sizes = (groups.value_counts(sort=False).to_numpy() / 2).astype(int)
        scenarios = SCENARIOS if corpus == "porsimplessent" else SCENARIOS[-1:]
        tasks += [(corpus, sizes, *scenario, shift) for scenario in scenarios for shift in (0.0, TRUE_SHIFT)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(simulate, tasks))


def reproduction_power() -> list[dict]:
    return [
        {
            "seed_variation": name,
            "sd_of_difference": spread,
            "seeds": seeds,
            "power": power(REPORTED_EFFECT, spread, EXTERNAL_ERROR, seeds, EXTERNAL_GROUPS),
            "half_width_95": half_width(spread**2, EXTERNAL_ERROR**2, seeds, EXTERNAL_GROUPS, 0.975),
        }
        for name, spread in SEED_SPREADS.items()
        for seeds in SEED_COUNTS
    ]


def markdown(rows: list[dict]) -> list[str]:
    names = list(rows[0])
    lines = ["| " + " | ".join(name.replace("_", " ") for name in names) + " |", "|" + "---|" * len(names)]
    for row in rows:
        cells = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description="Expected precision of the third stage, without any test result")
    parser.add_argument("study", choices=("p1", "p3"))
    parser.add_argument("--runs", action="append", default=[], help="CORPUS=CAMPAIGN with validation runs")
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    if options.study == "p3":
        rows = reproduction_power()
        text = [
            "# P3, expected power",
            "",
            "Accuracy in percentage points. Generated by `tools/plan_precision.py`.",
            "",
        ]
        text += [
            f"Reported difference between real pairs and individual training: {REPORTED_EFFECT}.",
            f"Evaluation error of the mean over the four sets: {EXTERNAL_ERROR}.",
            "",
        ]
        (SELECTION / "p3_power.md").write_text("\n".join([*text, *markdown(rows)]))
    else:
        names = defaultdict(list)
        for item in options.runs:
            corpus, campaign = item.split("=")
            names[corpus].append(campaign)
        found, simulated = portuguese_precision(names), coverage(options.workers)
        (SELECTION / "p1_precision.json").write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
        text = ["# P1, expected precision", "", "Macro-F1. Generated by `tools/plan_precision.py`.", ""]
        text += markdown([{"corpus": corpus, **values} for corpus, values in found.items()])
        text += ["## Coverage of the intervals in simulated data", "", *markdown(simulated)]
        (SELECTION / "p1_precision.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()

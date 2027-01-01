import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.project import default_project
from pair_aware.results.layout import relative_run_path
from pair_aware.results.loader import Run, load_runs

TIE = 0.002
LARGER_MODEL_GAIN = 0.005
LARGER_MODELS = {"bertimbau-large"}
SHARED_RATE = "shared_rate"
PARAMETERS = {
    SHARED_RATE: ("learning_rate",),
    "ce": ("learning_rate",),
    "margin": ("relation_weight", "margin"),
    "logistic": ("relation_weight",),
    "contrastive": ("relation_weight", "temperature"),
    "logreg": ("ngram_range", "stop_words", "lr_C"),
    "linear_svm": ("ngram_range", "stop_words", "svm_C"),
    "rbf_svm": ("ngram_range", "stop_words", "svm_C"),
    "random_forest": ("ngram_range", "stop_words", "rf_max_depth"),
    "ensemble": ("ngram_range", "stop_words", "svm_C", "rf_max_depth"),
}
RATES = ("ce", SHARED_RATE)
type Values = tuple[Any, ...]


@dataclass(frozen=True)
class Setting:
    values: Values
    mean: float
    spread: float
    runs: int
    seconds: float
    by_strategy: dict[str, float]


@dataclass(frozen=True)
class Group:
    corpus: str
    model: str
    family: str


def family_of(baseline: str | None, settings: dict) -> str:
    if baseline:
        return baseline.removeprefix("tfidf_").removeprefix("pairwise_")
    return settings["objective"]


def cell_of(
    corpus: str, model: str, baseline: str | None, settings: dict, shared: bool = False
) -> tuple[Group, Values]:
    family = SHARED_RATE if shared else family_of(baseline, settings)
    values = (settings[name] for name in PARAMETERS[family])
    group = Group(corpus, family if baseline else model, family)
    return group, tuple(tuple(value) if isinstance(value, list) else value for value in values)


def planned_cells(specs: list[RunSpec], shared: bool = False) -> dict[Group, dict[Values, set[Path]]]:
    cells: dict[Group, dict[Values, set[Path]]] = defaultdict(lambda: defaultdict(set))
    for spec in specs:
        group, values = cell_of(spec.corpus, spec.model, spec.baseline, spec.settings, shared)
        cells[group][values].add(relative_run_path(spec.identity()))
    return cells


def single_class(run: Run) -> bool:
    return not all(run.metrics[a] + run.metrics[b] for a, b in (("tp", "fp"), ("tn", "fn")))


def summarize(values: Values, runs: list[Run], shared: bool = False) -> Setting:
    by_strategy = defaultdict(list)
    for run in runs:
        name = f"{run.identity['strategy']} {run.identity['loss']}" if shared else run.identity["strategy"]
        by_strategy[name].append(run.metrics["f1_macro"])
    means = {name: fmean(scores) for name, scores in sorted(by_strategy.items())}
    alone = "individual ce" if shared else "individual"
    relational = [value for name, value in means.items() if name != alone]
    if (shared or runs[0].config["baseline"]) and relational and alone in means:
        mean = fmean([means[alone], fmean(relational)])
    else:
        mean = fmean(means.values())
    spreads = [stdev(scores) for scores in by_strategy.values() if len(scores) > 1]
    seconds = fmean(run.runtime["total_seconds"] for run in runs)
    return Setting(values, mean, fmean(spreads) if spreads else 0.0, len(runs), seconds, means)


def order_key(value: Any) -> tuple:
    return (value == "none", value) if isinstance(value, str) else (False, value)


def axes_of(planned: Iterable[Values]) -> list[list]:
    return [sorted(set(column), key=order_key) for column in zip(*planned)]


def distance(setting: Setting, axes: list[list]) -> float:
    return sum(abs(axis.index(value) - (len(axis) - 1) / 2) for value, axis in zip(setting.values, axes))


def choose(settings: list[Setting], axes: list[list]) -> Setting:
    best = max(setting.mean for setting in settings)
    tied = [setting for setting in settings if setting.mean >= best - TIE]
    return min(tied, key=lambda item: (distance(item, axes), [order_key(value) for value in item.values]))


def on_edge(setting: Setting, axes: list[list], names: Values) -> list[str]:
    return [
        f"{name}={value}"
        for name, value, axis in zip(names, setting.values, axes)
        if len(axis) > 2 and value in (axis[0], axis[-1])
    ]


def choose_model(chosen: dict[str, Setting]) -> str:
    base = {name: setting for name, setting in chosen.items() if name not in LARGER_MODELS}
    best = max(setting.mean for setting in base.values())
    winner = min((name for name in base if base[name].mean >= best - TIE), key=lambda name: base[name].seconds)
    larger = [name for name in chosen if name in LARGER_MODELS and chosen[name].mean > best + LARGER_MODEL_GAIN]
    return max(larger, key=lambda name: chosen[name].mean) if larger else winner


def collect(
    specs: list[RunSpec], runs: list[Run], failed: bool = False, shared: bool = False
) -> tuple[dict[Group, list[Setting]], dict[Group, list[list]], list[str]]:
    found = {relative_run_path(run.identity): run for run in runs}
    cells = planned_cells(specs, shared)
    planned = {path for by_values in cells.values() for paths in by_values.values() for path in paths}
    if extra := sorted(map(str, found.keys() - planned)):
        raise SystemExit(f"{len(extra)} runs are not part of the plan: {extra[:5]}")
    if (missing := sorted(map(str, planned - found.keys()))) and not failed:
        raise SystemExit(f"{len(missing)} planned runs are not complete: {missing[:5]}")
    settings, axes, discarded = {}, {}, []
    for group, by_values in sorted(cells.items(), key=lambda item: str(item[0])):
        kept = []
        for values, paths in by_values.items():
            if not paths <= found.keys() or any(single_class(found[path]) for path in paths):
                discarded.append(f"{group.corpus} {group.model} {group.family} {values}")
            else:
                kept.append(summarize(values, [found[path] for path in sorted(paths)], shared))
        if not kept:
            raise SystemExit(f"No stable setting for {group}")
        axes[group] = axes_of(by_values)
        settings[group] = sorted(kept, key=lambda item: [order_key(value) for value in item.values])
    return settings, axes, discarded


def table(group: Group, settings: list[Setting], chosen: Setting) -> list[str]:
    names = PARAMETERS[group.family]
    strategies = sorted({name for setting in settings for name in setting.by_strategy})
    header = [*names, *strategies, "mean", "sd over seeds", "runs", "seconds per run", "chosen"]
    lines = [f"### {group.corpus}, {group.model}, {group.family}", "", "| " + " | ".join(header) + " |"]
    lines.append("|" + "---|" * len(header))
    for setting in settings:
        scores = [f"{setting.by_strategy[name]:.4f}" for name in strategies]
        cells = [*map(str, setting.values), *scores, f"{setting.mean:.4f}", f"{setting.spread:.4f}"]
        cells += [str(setting.runs), f"{setting.seconds:.1f}", "yes" if setting is chosen else ""]
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def report(
    settings: dict[Group, list[Setting]], axes: dict[Group, list[list]], discarded: list[str], title: str
) -> tuple[str, dict]:
    chosen = {group: choose(items, axes[group]) for group, items in settings.items()}
    lines = [
        f"# {title}",
        "",
        "Validation macro-F1 at the natural threshold. Generated by `tools/choose_settings.py`.",
        "",
    ]
    selection: dict = {"settings": [], "models": {}}
    for group, items in settings.items():
        edges = on_edge(chosen[group], axes[group], PARAMETERS[group.family])
        lines += table(group, items, chosen[group])
        if edges:
            lines += [f"The choice lies on the edge of the grid: {', '.join(edges)}.", ""]
        selection["settings"].append(
            {
                "corpus": group.corpus,
                "model": group.model,
                "family": group.family,
                "values": dict(zip(PARAMETERS[group.family], chosen[group].values)),
                "mean": chosen[group].mean,
                "edge": edges,
                **({"conditions": chosen[group].by_strategy} if group.family == SHARED_RATE else {}),
            }
        )
    for corpus in sorted({group.corpus for group in settings if group.family in RATES}):
        by_model = {
            group.model: chosen[group] for group in settings if group.corpus == corpus and group.family in RATES
        }
        selection["models"][corpus] = choose_model(by_model)
        lines += [f"Model for `{corpus}`: `{selection['models'][corpus]}`.", ""]
    relational = {group.family for group in settings} & {"margin", "logistic", "contrastive"}
    if len(relational) == 3:
        means = {name: fmean(chosen[group].mean for group in chosen if group.family == name) for name in relational}
        selection["loss_means"] = means
        selection["reduced_data_loss"] = max(sorted(means), key=lambda name: means[name])
        lines += [f"Loss for reduced data: `{selection['reduced_data_loss']}`.", ""]
    if discarded:
        lines += ["Discarded as unstable or incomplete:", "", *(f"- {item}" for item in discarded), ""]
    return "\n".join(lines), selection


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the selection rules of docs/selection")
    parser.add_argument("--config", action="append", required=True, help="FILE or FILE:CORPUS")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--failed", action="store_true", help="Accept missing runs and discard their settings")
    parser.add_argument("--shared-rate", action="store_true", help="One learning rate for all conditions of a model")
    options = parser.parse_args()
    project = default_project()
    specs, runs = [], []
    for item in options.config:
        path, _, corpus = item.partition(":")
        campaign = load_campaign(Path(path), project.corpora_config)
        root = project.artifacts_dir / "exploratory" / campaign.name
        found, incomplete = load_runs(root)
        if incomplete:
            raise SystemExit(f"Invalid runs under {root}: {incomplete[:5]}")
        wanted = {corpus} if corpus else set(campaign.corpora)
        specs += [spec for spec in expand(campaign) if spec.corpus in wanted]
        runs += [run for run in found if run.identity["corpus"] in wanted]
    settings, axes, discarded = collect(specs, runs, options.failed, options.shared_rate)
    text, selection = report(settings, axes, discarded, options.title)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.with_suffix(".md").write_text(text)
    options.output.with_suffix(".json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    print(text)


if __name__ == "__main__":
    main()

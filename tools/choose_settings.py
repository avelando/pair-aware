import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.matrix import expand
from pair_aware.experiments.project import default_project
from pair_aware.results.layout import relative_run_path
from pair_aware.results.loader import Run, load_runs

TIE = 0.002
LARGER_MODEL_GAIN = 0.005
LARGER_MODELS = {"bertimbau-large"}
PARAMETERS = {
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


def family_of(run: Run) -> str:
    baseline = run.config["baseline"]
    if baseline:
        return baseline.removeprefix("tfidf_").removeprefix("pairwise_")
    return run.config["settings"]["objective"]


def group_of(run: Run) -> Group:
    family = family_of(run)
    model = run.identity["model"] if run.config["baseline"] is None else family
    return Group(run.identity["corpus"], model, family)


def values_of(run: Run) -> Values:
    settings = run.config["settings"]
    return tuple(
        tuple(value) if isinstance(value := settings[name], list) else value for name in PARAMETERS[family_of(run)]
    )


def single_class(run: Run) -> bool:
    return not all(run.metrics[a] + run.metrics[b] for a, b in (("tp", "fp"), ("tn", "fn")))


def summarize(runs: list[Run]) -> Setting:
    by_strategy = defaultdict(list)
    for run in runs:
        by_strategy[run.identity["strategy"]].append(run.metrics["f1_macro"])
    means = {name: fmean(values) for name, values in sorted(by_strategy.items())}
    relational = [value for name, value in means.items() if name != "individual"]
    if runs[0].config["baseline"] and relational and "individual" in means:
        mean = fmean([means["individual"], fmean(relational)])
    else:
        mean = fmean(means.values())
    spreads = [stdev(values) for values in by_strategy.values() if len(values) > 1]
    seconds = fmean(run.runtime["total_seconds"] for run in runs)
    return Setting(values_of(runs[0]), mean, fmean(spreads) if spreads else 0.0, len(runs), seconds, means)


def order_key(value: Any) -> tuple:
    return (value == "none", value) if isinstance(value, str) else (False, value)


def grids(settings: list[Setting]) -> list[list]:
    return [sorted(set(column), key=order_key) for column in zip(*(setting.values for setting in settings))]


def distance(setting: Setting, axes: list[list]) -> float:
    return sum(abs(axis.index(value) - (len(axis) - 1) / 2) for value, axis in zip(setting.values, axes))


def choose(settings: list[Setting]) -> Setting:
    axes = grids(settings)
    best = max(setting.mean for setting in settings)
    tied = [setting for setting in settings if setting.mean >= best - TIE]
    return min(tied, key=lambda item: (distance(item, axes), [order_key(value) for value in item.values]))


def on_edge(setting: Setting, settings: list[Setting], names: Values) -> list[str]:
    return [
        f"{name}={value}"
        for name, value, axis in zip(names, setting.values, grids(settings))
        if len(axis) > 2 and value in (axis[0], axis[-1])
    ]


def choose_model(chosen: dict[str, Setting]) -> str:
    base = {name: setting for name, setting in chosen.items() if name not in LARGER_MODELS}
    best = max(setting.mean for setting in base.values())
    winner = min((name for name in base if base[name].mean >= best - TIE), key=lambda name: base[name].seconds)
    larger = [name for name in chosen if name in LARGER_MODELS and chosen[name].mean > best + LARGER_MODEL_GAIN]
    return max(larger, key=lambda name: chosen[name].mean) if larger else winner


def check_complete(configs: list[Path], runs: list[Run], root: Path, failed: bool) -> None:
    corpora = default_project().corpora_config
    planned = {relative_run_path(spec.identity()) for path in configs for spec in expand(load_campaign(path, corpora))}
    found = {relative_run_path(run.identity) for run in runs}
    missing = sorted(map(str, planned - found))
    if missing and not failed:
        raise SystemExit(f"{len(missing)} planned runs are not complete under {root}: {missing[:5]}")


def collect(runs: list[Run]) -> tuple[dict[Group, list[Setting]], list[str]]:
    members: dict[Group, dict[Values, list[Run]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        members[group_of(run)][values_of(run)].append(run)
    settings, discarded = {}, []
    for group, by_values in sorted(members.items(), key=lambda item: str(item[0])):
        expected = max(len(items) for items in by_values.values())
        kept = []
        for values, items in by_values.items():
            if len(items) < expected or any(single_class(run) for run in items):
                discarded.append(f"{group.corpus} {group.model} {group.family} {values}")
            else:
                kept.append(summarize(items))
        if not kept:
            raise SystemExit(f"No stable setting for {group}")
        settings[group] = sorted(kept, key=lambda item: [order_key(value) for value in item.values])
    return settings, discarded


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


def report(settings: dict[Group, list[Setting]], discarded: list[str], title: str) -> tuple[str, dict]:
    chosen = {group: choose(items) for group, items in settings.items()}
    lines = [
        f"# {title}",
        "",
        "Validation macro-F1 at the natural threshold. Generated by `tools/choose_settings.py`.",
        "",
    ]
    selection: dict = {"settings": [], "models": {}}
    for group, items in settings.items():
        edges = on_edge(chosen[group], items, PARAMETERS[group.family])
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
            }
        )
    for corpus in sorted({group.corpus for group in settings if group.family == "ce"}):
        by_model = {group.model: chosen[group] for group in settings if group.corpus == corpus and group.family == "ce"}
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
    parser = argparse.ArgumentParser(description="Apply the selection rules of docs/protocol.md")
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--failed", action="store_true", help="Accept missing runs and discard their settings")
    options = parser.parse_args()
    corpora = default_project().corpora_config
    runs = []
    for path in options.config:
        root = default_project().artifacts_dir / "exploratory" / load_campaign(path, corpora).name
        found, incomplete = load_runs(root)
        if incomplete:
            raise SystemExit(f"Invalid runs under {root}: {incomplete[:5]}")
        check_complete([path], found, root, options.failed)
        runs += found
    settings, discarded = collect(runs)
    text, selection = report(settings, discarded, options.title)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.with_suffix(".md").write_text(text)
    options.output.with_suffix(".json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    print(text)


if __name__ == "__main__":
    main()

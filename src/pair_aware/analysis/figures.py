import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.ticker
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from pair_aware.paths import REPORT_DIR

INK, MUTED, GRID, BASELINE, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
COLORS, MARKERS = ("#257de0", "#f47230", "#00b894"), ("o", "s", "D")
WIDTH = 7.0
CORPORA = {
    "puntuguese": "Puntuguese",
    "fakebr": "Fake.br",
    "imdb_cad": "IMDb CAD",
    "paradetox": "ParaDetox",
}
SHIFTED = {
    "imdb_contrast_edited": "IMDb Contrast (edited)",
    "amazon_polarity": "Amazon Polarity",
    "civil_comments": "Civil Comments",
}
CONTRASTS = {
    "paired, all losses - individual ce": "Pairs, all losses − individual",
    "balanced - individual, ce": "Balanced batch − individual",
    "paired - balanced, ce": "Pairs − balanced batch",
    "real - random, all losses": "Original − random partner",
    "real - similarity, all losses": "Original − similar partner",
    "margin - ce, paired": "Margin − cross-entropy",
    "logistic - ce, paired": "Logistic − cross-entropy",
    "contrastive - ce, paired": "Contrastive − cross-entropy",
}
LINEAR = {
    f"pairwise_{short} {strategy} - tfidf_{short}, 100%": f"{name}, {partner}"
    for short, name in (("linear_svm", "SVM"), ("logreg", "Logistic reg."))
    for strategy, partner in (("random", "random"), ("similarity", "similar"), ("real", "original"))
}
TEXTS = {
    "fakebr": "Original text",
    "fakebr_neutralized": "Reduced cues",
    "fakebr_unpunctuated": "No punctuation",
}
PORTUGUESE = {"multiblimp_pt": "MultiBLiMP (agreement)", "porsimplessent": "PorSimplesSent", "museum_pt": "Museum-PT"}
MECHANISMS = {
    "balanced - individual, ce": "Balanced batch − individual",
    "random - balanced, ce": "Random partner − balanced batch",
    "real - random, margin": "Original − random partner, margin",
    "margin - ce, real": "Margin − cross-entropy, original",
    "real margin - individual ce": "Original with margin − individual",
    "pairwise_linear_svm real - tfidf_linear_svm": "Relational − conventional, SVM",
    "pairwise_logreg real - tfidf_logreg": "Relational − conventional, logistic",
    "real - random, pairwise_linear_svm": "Original − random, relational SVM",
    "real - random, pairwise_logreg": "Original − random, relational logistic",
}
HALVES = {"closest": "Closest half of the pairs", "farthest": "Farthest half of the pairs"}
PARTNERS = {
    "real - random, margin": "Original − random, margin",
    "real - random, ce": "Original − random, cross-entropy",
    "real - individual, ce": "Original − individual, cross-entropy",
    "margin - ce, real": "Margin − cross-entropy, original",
}
DOMAINS = {
    "mean of the external sets": "Mean of the four",
    "amazon_reviews": "Amazon",
    "yelp_reviews": "Yelp",
    "twitter_sentiment": "Twitter",
    "movie_sentences": "SST-2",
}
STEPS = {
    "real - individual, contrastive": "Original − individual",
    "balanced - individual, contrastive": "  Balanced − individual",
    "random - balanced, contrastive": "  Random − balanced",
    "real - random, contrastive": "  Original − random",
    "contrastive - ce, real": "Contrastive − cross-entropy",
}
ACCURACY = "Difference in accuracy (percentage points)"
DIFFERENCE = "Difference in macro-F1 (percentage points)"
FORMATS = ("pdf", "png")

STYLE: dict[Any, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.titlesize": 8.5,
    "axes.titlelocation": "left",
    "axes.labelcolor": MUTED,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.unicode_minus": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def series(names: dict[str, str]) -> dict[str, tuple[str, str, str]]:
    return {key: (label, color, marker) for (key, label), color, marker in zip(names.items(), COLORS, MARKERS)}


def panels(count: int, height: float, share_y: bool) -> tuple[Figure, list[Axes]]:
    figure = Figure(figsize=(WIDTH, height), layout="constrained")
    return figure, list(figure.subplots(1, count, sharey=share_y, squeeze=False)[0])


def interval(axes: Axes, frame: pd.DataFrame, place: list[float], look: tuple[str, str, str], across: bool) -> None:
    label, color, marker = look
    spread = [frame["value"] - frame["low_95"], frame["high_95"] - frame["value"]]
    options: dict[str, Any] = {"color": color, "marker": marker, "label": label, "markeredgecolor": "white"}
    options |= {"markersize": 4.5 if across else 5.5, "markeredgewidth": 0.5 if across else 1.0}
    if across:
        axes.errorbar(frame["value"], place, xerr=spread, linestyle="none", elinewidth=1.4, zorder=3, **options)
    else:
        axes.errorbar(place, frame["value"], yerr=spread, linewidth=1.5, elinewidth=1.0, zorder=3, **options)


def legend(figure: Figure, axes: Axes, columns: int) -> None:
    handles, labels = axes.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=columns, handletextpad=0.5, columnspacing=1.8)


def forest(
    data: pd.DataFrame,
    rows: dict[str, str],
    columns: dict[str, str],
    groups: dict[str, str],
    height: float,
    unit: str = DIFFERENCE,
) -> Figure:
    figure, all_axes = panels(len(columns), height, share_y=True)
    looks = series(groups)
    step = 0.3 if len(groups) > 1 else 0.0
    for axes, (dataset, title) in zip(all_axes, columns.items()):
        chosen = data[data["dataset"] == dataset]
        margin = chosen["margin"].max() if "margin" in chosen else float("nan")
        if margin == margin:
            axes.axvspan(-margin, margin, color=BAND, linewidth=0, label="Equivalence margin", zorder=0)
        axes.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        for index, (group, look) in enumerate(looks.items()):
            part = chosen[chosen["group"] == group].set_index("contrast").loc[list(rows)]
            shift = step * (index - (len(looks) - 1) / 2)
            interval(axes, part, [position + shift for position in range(len(rows))], look, across=True)
        bound = 1.08 * max(chosen["low_95"].abs().max(), chosen["high_95"].abs().max())
        axes.set_xlim(-bound, bound)
        axes.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 5, 10]))
        axes.grid(axis="x")
        axes.spines["left"].set_visible(False)
        axes.set_title(title)
    all_axes[0].set_yticks(range(len(rows)), list(rows.values()))
    all_axes[0].tick_params(axis="y", labelcolor=INK)
    all_axes[0].set_ylim(len(rows) - 0.5, -0.5)
    figure.supxlabel(unit, fontsize=8, color=MUTED)
    if len(groups) > 1:
        legend(figure, all_axes[0], len(groups) + 1)
    return figure


def main_comparisons(data: pd.DataFrame) -> Figure:
    data = data.assign(group=data["seeds"])
    seeds = {"five": "Five official seeds (planned tests)", "ten": "Ten seeds (supplementary)"}
    return forest(data, CONTRASTS, CORPORA, seeds, 3.7)


def linear_comparisons(data: pd.DataFrame) -> Figure:
    return forest(data.assign(group="all"), LINEAR, CORPORA, {"all": "Relational − individual"}, 2.4)


def external_comparisons(data: pd.DataFrame) -> Figure:
    return forest(data.assign(group="all"), CONTRASTS, SHIFTED, {"all": "Difference"}, 2.9)


def curves(data: pd.DataFrame, group: str, names: dict[str, str], ticks: tuple[int, ...]) -> Figure:
    figure, all_axes = panels(len(CORPORA), 2.5, share_y=False)
    for axes, (dataset, title) in zip(all_axes, CORPORA.items()):
        for index, (key, look) in enumerate(series(names).items()):
            part = data[(data["dataset"] == dataset) & (data[group] == key)].sort_values("fraction")
            shift = 1 + 0.07 * (index - (len(names) - 1) / 2)
            interval(axes, part, [shift * value for value in part["fraction"]], look, across=False)
        axes.set_xscale("log")
        axes.set_xticks(ticks, [str(value) for value in ticks])
        axes.minorticks_off()
        axes.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
        axes.grid(axis="y")
        axes.set_title(title)
    all_axes[0].set_ylabel("Macro-F1")
    figure.supxlabel("Training data (%, log scale)", fontsize=8, color=MUTED)
    legend(figure, all_axes[0], len(names))
    return figure


def learning_curves(data: pd.DataFrame) -> Figure:
    names = {"individual": "Individual texts", "random": "Random partner", "real": "Original partner"}
    return curves(data, "strategy", names, (10, 25, 50, 100))


def equal_updates(data: pd.DataFrame) -> Figure:
    names = {"own": "Fewer updates with less data", "same as 100%": "Same updates as with 100%"}
    return curves(data, "updates", names, (10, 25, 100))


def levels(data: pd.DataFrame, group: str, names: dict[str, str], rows: tuple[str, dict[str, str]]) -> Figure:
    figure, (axes,) = panels(1, 2.3, share_y=False)
    column, labels = rows
    for index, (key, look) in enumerate(series(names).items()):
        part = data[data[group] == key].set_index(column).loc[list(labels)]
        shift = 0.22 * (index - (len(names) - 1) / 2)
        interval(axes, part, [position + shift for position in range(len(labels))], look, across=True)
    axes.set_yticks(range(len(labels)), list(labels.values()))
    axes.tick_params(axis="y", labelcolor=INK)
    axes.set_ylim(len(labels) - 0.5, -0.5)
    axes.grid(axis="x")
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Macro-F1")
    legend(figure, axes, len(names))
    return figure


def surface_readers(data: pd.DataFrame) -> Figure:
    names = {
        "surface features only": "Surface features only",
        "TF-IDF logistic regression": "TF-IDF, logistic regression",
        "Transformer": "Transformer",
    }
    figure = levels(data, "reads", names, ("dataset", CORPORA))
    figure.axes[0].axvline(0.5, color=MUTED, linewidth=1.2, linestyle=(0, (4.5, 3)), zorder=1)
    figure.axes[0].annotate(
        "Chance, 0.5", (0.5, len(CORPORA) - 0.62), (4, 0), textcoords="offset points", color=MUTED, va="center"
    )
    figure.axes[0].set_xlim(0.45, 1.0)
    return figure


def fakebr_variants(data: pd.DataFrame) -> Figure:
    names = {"individual": "Individual texts", "random": "Random partner", "real": "Original partner"}
    return levels(data, "strategy", names, ("text", TEXTS))


def portuguese_pairs(data: pd.DataFrame) -> Figure:
    return forest(data.assign(group="all"), MECHANISMS, PORTUGUESE, {"all": "Difference"}, 3.0)


def pair_closeness(data: pd.DataFrame) -> Figure:
    chosen = {name: CORPORA[name] for name in ("puntuguese", "imdb_cad", "paradetox")}
    return forest(data.assign(group=data["half"]), PARTNERS, chosen, HALVES, 2.5)


def paircfr(data: pd.DataFrame) -> Figure:
    return forest(data.assign(group="all"), STEPS, DOMAINS, {"all": "Difference"}, 2.3, ACCURACY)


FIGURES: dict[str, Callable[[pd.DataFrame], Figure]] = {
    "main_comparisons": main_comparisons,
    "learning_curves": learning_curves,
    "linear_comparisons": linear_comparisons,
    "surface_readers": surface_readers,
    "fakebr_variants": fakebr_variants,
    "external_comparisons": external_comparisons,
    "equal_updates": equal_updates,
    "portuguese_pairs": portuguese_pairs,
    "pair_closeness": pair_closeness,
    "paircfr": paircfr,
}


def draw(folder: Path) -> list[Path]:
    written = []
    with mpl.rc_context(STYLE):
        for name, function in FIGURES.items():
            if not (folder / "data" / f"{name}.csv").is_file():
                continue
            data = pd.read_csv(folder / "data" / f"{name}.csv")
            figure = function(data.rename(columns={"mean": "value", "difference": "value"}))
            for kind in FORMATS:
                path = folder / f"{name}.{kind}"
                metadata = {"CreationDate": None} if kind == "pdf" else {"Software": None}
                figure.savefig(path, dpi=300, metadata=metadata)
                written.append(path)
    return written


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.analysis.figures")
    parser.add_argument("--folder", type=Path, default=REPORT_DIR / "figures")
    options = parser.parse_args(arguments)
    for path in draw(options.folder):
        print(path.name)


if __name__ == "__main__":
    main()

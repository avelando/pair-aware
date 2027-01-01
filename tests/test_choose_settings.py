from pathlib import Path

import choose_settings as tool
import pytest

from pair_aware.experiments.matrix import RunSpec
from pair_aware.results.loader import Run


def cell(value, f1, seed=7, strategy="individual", model="base", loss="ce", settings=None, baseline=None, seconds=10):
    settings = settings or {"objective": loss, "learning_rate": value}
    name = "-".join(str(item) for item in settings.values()).replace(" ", "")
    spec = RunSpec("a", "pt", model, strategy, loss, name, seed, 1.0, False, (), baseline, settings)
    run = Run(
        Path("x"),
        spec.identity(),
        {"baseline": baseline, "settings": settings},
        {"f1_macro": f1, "tp": 1, "fp": 1, "tn": 1, "fn": 1},
        None,
        {"total_seconds": seconds},
    )
    return spec, run


def collect(cells, dropped=(), failed=False):
    specs = [spec for spec, _ in cells]
    return tool.collect(specs, [run for _, run in cells if run not in dropped], failed)


def chosen(cells, **options):
    settings, axes, discarded = collect(cells, **options)
    return [tool.choose(items, axes[group]) for group, items in settings.items()], discarded


def test_mean_over_seeds_decides_and_ties_go_to_the_middle_then_the_smaller_value():
    clear = [cell(2e-5, 0.80), cell(2e-5, 0.84, 11), cell(3e-5, 0.81), cell(3e-5, 0.81, 11)]
    assert [item.values for item in chosen(clear)[0]] == [(2e-5,)]
    tied = [cell(2e-5, 0.8015), cell(3e-5, 0.8000), cell(5e-5, 0.8010)]
    assert [item.values for item in chosen(tied)[0]] == [(3e-5,)]
    ends = [cell(2e-5, 0.8015), cell(3e-5, 0.7000), cell(5e-5, 0.8020)]
    assert [item.values for item in chosen(ends)[0]] == [(2e-5,)]


def test_single_class_or_missing_runs_discard_a_setting():
    cells = [cell(rate, f1, seed) for rate, f1 in ((2e-5, 0.9), (3e-5, 0.8), (5e-5, 0.95)) for seed in (7, 11)]
    cells[0][1].metrics.update(tp=0, fp=0)
    dropped = [cells[-1][1]]
    with pytest.raises(SystemExit, match="1 planned runs are not complete"):
        chosen(cells, dropped=dropped)
    selection, discarded = chosen(cells, dropped=dropped, failed=True)
    assert [item.values for item in selection] == [(3e-5,)]
    assert len(discarded) == 2
    same_seed = [run for _, run in cells if run.identity["seed"] == 11]
    with pytest.raises(SystemExit, match="No stable setting"):
        chosen(cells, dropped=same_seed, failed=True)


def test_runs_outside_the_plan_are_rejected():
    planned, extra = cell(2e-5, 0.8), cell(7e-5, 0.9)
    with pytest.raises(SystemExit, match="1 runs are not part of the plan"):
        tool.collect([planned[0]], [planned[1], extra[1]], True)


def test_ties_and_edges_use_the_planned_grid_when_a_value_is_discarded():
    cells = [cell(2e-5, 0.8), cell(3e-5, 0.8), cell(5e-5, 0.8)]
    cells[2][1].metrics.update(tn=0, fn=0)
    assert [item.values for item in chosen(cells)[0]] == [(3e-5,)]
    cells[0][1].metrics.update(f1_macro=0.9)
    settings, axes, _ = collect(cells)
    ((group, items),) = settings.items()
    assert tool.on_edge(tool.choose(items, axes[group]), axes[group], ("learning_rate",)) == ["learning_rate=2e-05"]
    two = collect(cells[:2])[1]
    assert tool.on_edge(items[0], two[group], ("learning_rate",)) == []


def test_relational_setting_is_the_mean_over_strategies():
    cells = [
        cell(
            None, f1, strategy=strategy, loss="logistic", settings={"objective": "logistic", "relation_weight": weight}
        )
        for weight, scores in ((0.5, (0.9, 0.5, 0.5)), (1.0, (0.7, 0.7, 0.7)))
        for strategy, f1 in zip(("real", "random", "similarity"), scores)
    ]
    (setting,) = chosen(cells)[0]
    assert setting.values == (1.0,) and setting.mean == pytest.approx(0.7)


def test_linear_counterparts_share_one_setting_with_equal_weight():
    def linear(c, f1, strategy, baseline):
        settings = {"ngram_range": (1, 1), "stop_words": "none", "lr_C": c}
        return cell(None, f1, strategy=strategy, model=baseline, loss="x", settings=settings, baseline=baseline)

    cells = [
        linear(1.0, 0.9, "individual", "tfidf_logreg"),
        linear(1.0, 0.6, "random", "pairwise_logreg"),
        linear(1.0, 0.6, "real", "pairwise_logreg"),
        linear(10.0, 0.7, "individual", "tfidf_logreg"),
        linear(10.0, 0.7, "random", "pairwise_logreg"),
        linear(10.0, 0.7, "real", "pairwise_logreg"),
    ]
    (setting,) = chosen(cells)[0]
    assert setting.values == ((1, 1), "none", 1.0) and setting.mean == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("large", "mbert", "expected"),
    [(0.8049, 0.70, "bertimbau-base"), (0.8061, 0.70, "bertimbau-large"), (0.70, 0.8015, "mbert")],
)
def test_model_rule_prefers_cheaper_ties_and_requires_a_gain_for_the_large_model(large, mbert, expected):
    cells = [
        cell(2e-5, 0.80, model="bertimbau-base", seconds=10),
        cell(2e-5, mbert, model="mbert", seconds=9),
        cell(2e-5, large, model="bertimbau-large", seconds=30),
    ]
    text, selection = tool.report(*collect(cells), "E1")
    assert selection["models"] == {"a": expected}
    assert f"`{expected}`" in text


def test_one_learning_rate_is_chosen_for_all_conditions_of_a_model():
    def at(rate, scores):
        names = (("individual", "ce"), ("real", "ce"), ("real", "margin"), ("real", "contrastive"))
        return [
            cell(rate, f1, strategy=strategy, loss=loss, settings={"objective": loss, "learning_rate": rate})
            for (strategy, loss), f1 in zip(names, scores)
        ]

    cells = at(2e-5, (0.90, 0.60, 0.60, 0.60)) + at(3e-5, (0.80, 0.80, 0.80, 0.80)) + at(5e-5, (0.70, 0.7, 0.7, 0.7))
    found, axes, _ = tool.collect([spec for spec, _ in cells], [run for _, run in cells], shared=True)
    ((group, items),) = found.items()
    setting = tool.choose(items, axes[group])
    assert group.family == tool.SHARED_RATE and setting.values == (3e-5,)
    assert items[0].mean == pytest.approx(0.75) and setting.by_strategy["real margin"] == 0.80
    _, selection = tool.report(found, axes, [], "P1")
    assert selection["models"] == {"a": "base"}
    assert selection["settings"][0]["conditions"]["individual ce"] == 0.80

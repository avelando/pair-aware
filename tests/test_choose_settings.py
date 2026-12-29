from pathlib import Path

import choose_settings as tool
import pytest

from pair_aware.results.loader import Run


def run(value, f1, seed=7, strategy="individual", model="base", loss="ce", settings=None, baseline=None, seconds=10):
    return Run(
        Path("x"),
        {"corpus": "a", "model": model, "strategy": strategy, "loss": loss, "seed": seed},
        {"baseline": baseline, "settings": settings or {"objective": loss, "learning_rate": value}},
        {"f1_macro": f1, "tp": 1, "fp": 1, "tn": 1, "fn": 1},
        None,
        {"total_seconds": seconds},
    )


def chosen(runs):
    settings, discarded = tool.collect(runs)
    return {group: tool.choose(items) for group, items in settings.items()}, discarded


def test_mean_over_seeds_decides_and_ties_go_to_the_middle_then_the_smaller_value():
    clear = [run(2e-5, 0.80), run(2e-5, 0.84, 11), run(3e-5, 0.81), run(3e-5, 0.81, 11)]
    assert [item.values for item in chosen(clear)[0].values()] == [(2e-5,)]
    tied = [run(2e-5, 0.8015), run(3e-5, 0.8000), run(5e-5, 0.8010)]
    assert [item.values for item in chosen(tied)[0].values()] == [(3e-5,)]
    ends = [run(2e-5, 0.8015), run(3e-5, 0.7000), run(5e-5, 0.8020)]
    assert [item.values for item in chosen(ends)[0].values()] == [(2e-5,)]


def test_single_class_or_missing_runs_discard_a_setting():
    runs = [run(2e-5, 0.9), run(2e-5, 0.9, 11), run(3e-5, 0.8), run(3e-5, 0.8, 11), run(5e-5, 0.95)]
    runs[0].metrics.update(tp=0, fp=0)
    selection, discarded = chosen(runs)
    assert [item.values for item in selection.values()] == [(3e-5,)]
    assert len(discarded) == 2


def test_relational_setting_is_the_mean_over_strategies():
    def settings(weight):
        return {"objective": "logistic", "relation_weight": weight}

    runs = [
        run(None, f1, strategy=strategy, loss="logistic", settings=settings(weight))
        for weight, scores in ((0.5, (0.9, 0.5, 0.5)), (1.0, (0.7, 0.7, 0.7)))
        for strategy, f1 in zip(("real", "random", "similarity"), scores)
    ]
    (setting,) = chosen(runs)[0].values()
    assert setting.values == (1.0,) and setting.mean == pytest.approx(0.7)


def test_linear_counterparts_share_one_setting_with_equal_weight():
    def linear(c, f1, strategy, baseline):
        settings = {"ngram_range": [1, 1], "stop_words": "none", "lr_C": c}
        return run(None, f1, strategy=strategy, loss="x", settings=settings, baseline=baseline)

    runs = [
        linear(1.0, 0.9, "individual", "tfidf_logreg"),
        linear(1.0, 0.6, "random", "pairwise_logreg"),
        linear(1.0, 0.6, "real", "pairwise_logreg"),
        linear(10.0, 0.7, "individual", "tfidf_logreg"),
        linear(10.0, 0.7, "random", "pairwise_logreg"),
        linear(10.0, 0.7, "real", "pairwise_logreg"),
    ]
    (setting,) = chosen(runs)[0].values()
    assert setting.values == ((1, 1), "none", 1.0) and setting.mean == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("large", "mbert", "expected"),
    [(0.8049, 0.70, "bertimbau-base"), (0.8061, 0.70, "bertimbau-large"), (0.70, 0.8015, "mbert")],
)
def test_model_rule_prefers_cheaper_ties_and_requires_a_gain_for_the_large_model(large, mbert, expected):
    runs = [
        run(2e-5, 0.80, model="bertimbau-base", seconds=10),
        run(2e-5, mbert, model="mbert", seconds=9),
        run(2e-5, large, model="bertimbau-large", seconds=30),
    ]
    settings, discarded = tool.collect(runs)
    text, selection = tool.report(settings, discarded, "E1")
    assert selection["models"] == {"a": expected}
    assert f"`{expected}`" in text


def test_edges_are_reported_only_for_grids_of_three_or_more_values():
    settings, _ = tool.collect([run(2e-5, 0.9), run(3e-5, 0.8), run(5e-5, 0.7)])
    ((_, items),) = settings.items()
    assert tool.on_edge(tool.choose(items), items, ("learning_rate",)) == ["learning_rate=2e-05"]
    assert tool.on_edge(items[0], items[:2], ("learning_rate",)) == []

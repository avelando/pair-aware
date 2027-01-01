import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from pair_aware.analysis import compare as tool
from pair_aware.analysis.contrasts import (
    CURVE,
    FULL,
    Condition,
    Contrast,
    neural,
    primary,
    secondary,
)
from pair_aware.analysis.inference import equivalence_p, estimate, holm, sign_flip, swap_permutation
from pair_aware.analysis.resampling import build_design, group_counts, run_metrics
from pair_aware.analysis.table import affected_seeds, build_table, compare, matched
from pair_aware.evaluation import evaluate
from pair_aware.results.integrity import metrics_for
from pair_aware.results.loader import load_runs
from pair_aware.results.writer import write_run

SEEDS = (13, 21, 42, 73, 101)


def examples(pairs=30, suffixes=("a", "b")):
    rows = [(f"{pair}.{suffixes[1 - label]}", str(pair), label) for pair in range(pairs) for label in (1, 0)]
    frame = pd.DataFrame(rows, columns=["example_id", "pair_id", "label"])
    groups = pd.Series([f"g{int(pair) // 2 if int(pair) < 6 else pair}" for pair in frame["pair_id"]])
    return frame, groups.set_axis(frame["example_id"])


def scored(frame, quality, seed, rounded=False):
    noise = np.random.default_rng(seed).normal(size=len(frame))
    scores = quality * (2 * frame["label"] - 1) + noise
    scores = scores.round() if rounded else scores
    return frame.assign(score=scores, probability=1 / (1 + np.exp(-scores)))


@pytest.mark.parametrize("rounded", [False, True])
def test_metrics_equal_the_reference_implementations_in_every_resample(rounded):
    frame, groups = examples()
    predictions = scored(frame, 0.5, 1, rounded)
    design = build_design(groups, 20, 3)
    result = run_metrics(predictions.sample(frac=1, random_state=0), design, 0.3)
    reference = evaluate(predictions)
    for name in ("f1_macro", "mcc", "accuracy", "balanced_accuracy", "roc_auc", "pairwise_accuracy"):
        assert result[name][0] == pytest.approx(reference[name])
    assert result["pair_exact_match"][0] == pytest.approx(reference["pair_exact_match"])
    assert result["fitted_f1_macro"][0] == pytest.approx(evaluate(predictions, 0.3)["f1_macro"])
    aligned = predictions.set_index("example_id").loc[design.example_ids]
    for draw in range(1, 21):
        repeats = design.weights[draw, design.groups].astype(int)
        labels, scores = np.repeat(aligned["label"], repeats), np.repeat(aligned["score"], repeats)
        assert result["roc_auc"][draw] == pytest.approx(roc_auc_score(labels, scores))
        assert result["f1_macro"][draw] == pytest.approx(f1_score(labels, scores > 0, average="macro"))
        assert result["mcc"][draw] == pytest.approx(matthews_corrcoef(labels, scores > 0))


def test_members_of_a_group_are_always_resampled_together():
    _, groups = examples()
    design = build_design(groups, 50, 0)
    repeats = pd.DataFrame(design.weights[:, design.groups].T, index=groups.to_numpy())
    assert (repeats.groupby(level=0).nunique() == 1).all().all()
    assert (design.weights.sum(axis=1) == groups.nunique()).all()


def test_estimate_recovers_known_variances():
    differences = np.array([0.01, 0.03, 0.02, 0.00, 0.04])
    resampled = np.array([0.01, 0.02, 0.03])
    result = estimate(differences, resampled, 100, margin=0.1)
    training, evaluation = differences.var(ddof=1) / 5, 1e-4
    assert result.difference == pytest.approx(0.02)
    assert (result.training_variance, result.evaluation_variance) == pytest.approx((training, evaluation))
    degrees = (training + evaluation) ** 2 / (training**2 / 4 + evaluation**2 / 99)
    assert result.degrees_of_freedom == pytest.approx(degrees)
    half = stats.t.ppf(0.975, degrees) * np.sqrt(training + evaluation)
    assert (result.low_95, result.high_95) == pytest.approx((0.02 - half, 0.02 + half))
    assert (result.seeds_positive, result.seeds_negative) == (4, 0)
    assert result.standardized == pytest.approx(0.8 * 0.02 / differences.std(ddof=1))


def test_deterministic_and_identical_conditions():
    fixed = estimate(np.array([0.02]), np.array([0.01, 0.03]), 50)
    assert fixed.training_variance == 0
    assert fixed.degrees_of_freedom == pytest.approx(49)
    same = estimate(np.zeros(5), np.zeros(10), 50, margin=0.01)
    assert (same.p_value, same.p_equivalence, same.low_95, same.high_95) == (1.0, 0.0, 0.0, 0.0)


def test_p_value_agrees_with_the_interval_and_equivalence_with_its_90_percent_interval():
    generator = np.random.default_rng(0)
    for _ in range(200):
        centre = generator.normal(0, 0.01)
        result = estimate(generator.normal(centre, 0.005, 5), generator.normal(centre, 0.004, 200), 300, margin=0.01)
        assert (result.p_value < 0.05) == (result.low_95 > 0 or result.high_95 < 0)
        assert (result.p_equivalence < 0.05) == (result.low_90 > -0.01 and result.high_90 < 0.01)
    assert np.isnan(equivalence_p(0.0, 0.1, 10, None))


def test_coverage_with_five_seeds_is_close_to_nominal():
    generator, hits, trials = np.random.default_rng(5), 0, 600
    for _ in range(trials):
        cells = (
            generator.normal(0, 0.006, (5, 1)) + generator.normal(0, 0.13, 200) + generator.normal(0, 0.25, (5, 200))
        )
        means = cells.mean(axis=0)
        resampled = (generator.multinomial(200, np.full(200, 1 / 200), 300) @ means) / 200
        result = estimate(cells.mean(axis=1), resampled, 200)
        hits += result.low_95 <= 0 <= result.high_95
    assert 0.93 <= hits / trials <= 0.99


def test_holm_equals_hand_computed_values():
    assert holm(np.array([0.01, 0.04, 0.03, np.nan])) == pytest.approx([0.03, 0.06, 0.06, np.nan], nan_ok=True)
    assert holm(np.array([0.5, 0.9])) == pytest.approx([1.0, 1.0])


def test_sign_flip_has_the_floor_of_its_number_of_seeds():
    assert sign_flip(np.ones(5)) == pytest.approx(2 / 32)
    assert sign_flip(np.array([1.0, -1.0])) == 1
    assert np.isnan(sign_flip(np.array([1.0])))


def test_group_permutation_equals_the_exact_distribution():
    size = 10
    labels, groups = np.tile([1, 0], size), np.repeat(np.arange(size), 2)
    good = group_counts(labels, labels, groups, size)[None]
    bad = group_counts(labels, 1 - labels, groups, size)[None]
    exact = 2 / 2**size
    assert swap_permutation([(good, bad)], 40_000, 0) == pytest.approx(exact, abs=0.001)
    assert swap_permutation([(good, good)], 100, 0) == 1
    mixed = good.copy()
    mixed[:, :2] = bad[:, :2]
    assert swap_permutation([(good, mixed)], 40_000, 0) == pytest.approx(2 / 4, abs=0.02)


def test_families_follow_the_plan():
    contrasts = primary()
    tests = pd.Series([item.family for item in contrasts]).value_counts() * len(tool.MARGINS)
    assert tests.to_dict() == {"H0": 4, "H1": 4, "H2": 4, "H3a": 4, "H3b": 4, "H4": 12, "H5": 8}
    names = [item.name for item in (*contrasts, *secondary())]
    assert len(set(names)) == len(names)
    overall = contrasts[0]
    assert len(overall.plus) == 12
    assert {second for _, second in overall.plus} == {neural("individual", "ce")}


def test_evidence_follows_what_was_known():
    h1, h5 = primary()[1], primary()[-1]
    assert tool.evidence("imdb_cad", h1, "f1_macro") == "confirmatory"
    assert tool.evidence("puntuguese", h1, "f1_macro") == "specified after observation"
    assert tool.evidence("puntuguese", h5, "f1_macro") == "confirmatory"
    assert tool.evidence("imdb_cad", h1, "roc_auc") == "secondary"
    assert tool.evidence("imdb_contrast_edited", h1, "f1_macro") == "secondary"
    assert tool.evidence("imdb_cad", secondary()[0], "f1_macro") == "secondary"
    assert tool.evidence("imdb_cad", secondary()[-1], "f1_macro") == "specified after observation"


def store(root, corpus, condition, frame, quality, seeds, external=False, collapsed=()):
    model, strategy, loss, fraction = condition
    for seed in seeds:
        predictions = scored(frame, quality, [seed, fraction, len(strategy)])
        final = 0.69 if seed in collapsed else 0.2
        write_run(
            root,
            {
                "corpus": corpus,
                "language": "en",
                "model": "bert" if model == "transformer" else model,
                "strategy": strategy,
                "loss": loss,
                "configuration": f"fraction_{fraction:03d}",
                "seed": seed,
            },
            {
                "baseline": None if model == "transformer" else model,
                "nominal_fraction": fraction / 100,
                "effective_fraction": fraction / 100 + 0.001 * (fraction < 100),
                "deterministic": len(seeds) == 1,
                "settings": {},
            },
            metrics_for(predictions, 0.1, {}),
            predictions,
            [{"epoch": 1, "train_ce": final}] if model == "transformer" else None,
            {"total_seconds": 1.0},
        )


def test_pairing_by_seed_deterministic_models_and_failed_runs(tmp_path):
    frame, groups = examples()
    first, second = neural("balanced", "ce"), neural("individual", "ce")
    fixed = Condition("tfidf_logreg", "individual", "none", FULL)
    store(tmp_path, "c", first, frame, 2.0, SEEDS, collapsed=(42,))
    store(tmp_path, "c", second, frame, 0.5, SEEDS)
    store(tmp_path, "c", fixed, frame, 1.0, (13,))
    runs, incomplete = load_runs(tmp_path, "c")
    assert not incomplete
    table = build_table(runs, build_design(groups, 100, 0))
    contrast = Contrast("H1", "test", ((first, second),))
    differences, _ = matched(table, contrast, "f1_macro", set())
    stored = {
        (run.identity["strategy"], run.identity["seed"]): run.metrics["f1_macro"]
        for run in runs
        if run.identity["model"] == "bert"
    }
    assert differences == pytest.approx([stored["balanced", seed] - stored["individual", seed] for seed in SEEDS])
    assert affected_seeds(table, contrast) == {42}
    assert compare(table, contrast, "f1_macro", excluded={42}).seeds == 4
    against = compare(table, Contrast("secondary", "x", ((first, fixed),)), "f1_macro")
    assert against.seeds == 5


def test_complete_analysis_can_be_repeated_from_published_files(tmp_path, monkeypatch):
    needed = set().union(*(item.conditions for item in (*primary(), *secondary())))
    root, evaluation = tmp_path / "runs", tmp_path / "evaluation"
    monkeypatch.setattr(tool, "MARGINS", {"imdb_cad": 0.0056})
    frame, groups = examples(20, ("original", "contrast"))
    for corpus in ("imdb_cad", "imdb_contrast"):
        (evaluation / corpus).mkdir(parents=True)
        rows = [json.dumps({"example_id": key, "group_id": value, "text": "x"}) for key, value in groups.items()]
        (evaluation / corpus / "test.jsonl").write_text("\n".join(rows))
        for condition in needed:
            if condition.fraction != CURVE:
                store(root, corpus, condition, frame, 1.0, SEEDS[:2])
    options = ["--root", str(root), "--draws", "50", "--permutations", "50", "--workers", "1"]
    tool.main([*options, "--evaluation", str(evaluation), "--output", str(tmp_path / "a")])
    first = {path.name: path.read_bytes() for path in (tmp_path / "a").glob("*.csv")}
    tool.main([*options, "--evaluation", str(tmp_path / "absent"), "--output", str(tmp_path / "a")])
    assert first == {path.name: path.read_bytes() for path in (tmp_path / "a").glob("*.csv")}
    table = pd.read_csv(tmp_path / "a" / "primary.csv")
    assert len(table) == 10
    assert (table["p_holm"] >= table["p_value"] - 1e-12).all()
    assert set(table["outcome"]) <= {"difference", "equivalent", "inconclusive", "difference within the margin"}
    levels = pd.read_csv(tmp_path / "a" / "levels.csv")
    edited = levels[levels["dataset"] == "imdb_contrast_edited"]
    assert "pairwise_accuracy" not in set(edited["metric"])
    assert "area" in set(levels["fraction"].astype(str))


def test_missing_conditions_stop_the_analysis(tmp_path):
    frame, groups = examples()
    store(tmp_path, "c", neural("individual", "ce"), frame, 1.0, SEEDS)
    table = build_table(load_runs(tmp_path, "c")[0], build_design(groups, 10, 0))
    with pytest.raises(ValueError, match="lacks"):
        tool.check_complete(table, "c")

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from pair_aware.baselines import CONVENTIONAL, PAIRWISE, train_baseline
from pair_aware.baselines import train as training
from pair_aware.baselines.estimators import ScoreCalibration, SoftVotingModel

PARAMS = {"stop_words": None, "rf_n_estimators": 20}


def corpus(size, seed):
    generator = np.random.default_rng(seed)
    words = [f"word{index}" for index in range(30)]
    rows = []
    for index in range(size):
        shared = " ".join(generator.choice(words, 4))
        for suffix, label, marker in (("p", 1, "funny joke"), ("n", 0, "plain fact")):
            rows.append(
                (f"{seed}-{index}{suffix}", f"{index}", f"{index}", f"group{index} {shared} {marker}", label, "pt")
            )
    return pd.DataFrame(rows, columns=["example_id", "pair_id", "group_id", "text", "label", "language"]).assign(
        split="train"
    )


def pair_frame(train, shift=0):
    positive = train[train["label"] == 1]["example_id"].to_numpy()
    negative = train[train["label"] == 0]["example_id"].to_numpy()
    return pd.DataFrame({"positive_id": positive, "negative_id": np.roll(negative, shift)})


def shuffled_pairs(pairs):
    return None if pairs is None else pairs.sample(frac=1, random_state=2)


def fit(name, train, pairs, seed, params):
    rebuild = (lambda subset: pair_frame(subset, 1)) if name in PAIRWISE else None
    return train_baseline(name, train, pairs, seed, params, rebuild)


@pytest.fixture(scope="module")
def data():
    return corpus(30, 1), corpus(8, 2)


@pytest.mark.parametrize("name", [*CONVENTIONAL, *PAIRWISE])
def test_learns_separable_task(data, name):
    train, held_out = data
    pairs = pair_frame(train, 1) if name in PAIRWISE else None
    model = fit(name, train, pairs, 13, PARAMS)
    scores = model.score(held_out["text"])
    probability = model.probability(held_out["text"])
    assert ((scores > 0).astype(int) == held_out["label"]).all()
    assert ((probability >= 0) & (probability <= 1)).all()
    assert probability[held_out["label"] == 1].min() > probability[held_out["label"] == 0].max()
    again = fit(name, train.sample(frac=1, random_state=1), shuffled_pairs(pairs), 13, PARAMS)
    np.testing.assert_array_equal(scores, again.score(held_out["text"]))
    np.testing.assert_array_equal(probability, again.probability(held_out["text"]))
    assert model.record == again.record
    if not model.seed_dependent:
        other = fit(name, train, pairs, 101, PARAMS)
        np.testing.assert_allclose(scores, other.score(held_out["text"]))
        np.testing.assert_allclose(probability, other.probability(held_out["text"]))


def test_seed_dependence_flags(data):
    train, _ = data
    flags = {name: train_baseline(name, train, None, 13, PARAMS).seed_dependent for name in CONVENTIONAL}
    assert flags == {
        "tfidf_logreg": False,
        "tfidf_linear_svm": False,
        "tfidf_rbf_svm": False,
        "tfidf_random_forest": True,
        "tfidf_ensemble": True,
    }


@pytest.mark.parametrize("name", PAIRWISE)
def test_different_pairings_give_different_models(data, name):
    train, held_out = data
    first = train_baseline(name, train, pair_frame(train, 0), 13, PARAMS, lambda subset: pair_frame(subset, 0))
    second = train_baseline(name, train, pair_frame(train, 7), 13, PARAMS, lambda subset: pair_frame(subset, 7))
    assert not np.allclose(first.score(held_out["text"]), second.score(held_out["text"]))


@pytest.mark.parametrize("name", CONVENTIONAL)
def test_conventional_rejects_pairs(data, name):
    train, _ = data
    with pytest.raises(ValueError):
        train_baseline(name, train, pair_frame(train), 13, PARAMS)


@pytest.mark.parametrize("name", PAIRWISE)
def test_pairwise_rejects_bad_pairs(data, name):
    train, held_out = data
    swapped = pair_frame(train).rename(columns={"positive_id": "negative_id", "negative_id": "positive_id"})
    repeated = pd.concat([pair_frame(train).head(1)] * len(pair_frame(train)), ignore_index=True)
    for pairs in (None, swapped, repeated, pair_frame(held_out)):
        with pytest.raises(ValueError):
            fit(name, train, pairs, 13, PARAMS)


def test_vocabulary_comes_from_training_only(data):
    train, held_out = data
    validation = held_out.assign(text=held_out["text"] + " unseenvalidationword")
    model = train_baseline("tfidf_logreg", train, None, 13, PARAMS)
    model.score(validation["text"])
    assert "unseenvalidationword" not in model.vectorizer.vocabulary_


def test_corpus_stopwords_by_default(data):
    train, _ = data
    text = train.assign(text=train["text"] + " que para")
    model = train_baseline("tfidf_logreg", text, None, 13, None)
    assert "que" not in model.vectorizer.vocabulary_
    kept = train_baseline("tfidf_logreg", text, None, 13, PARAMS)
    assert "que" in kept.vectorizer.vocabulary_


def test_unknown_names_and_parameters(data):
    train, _ = data
    with pytest.raises(ValueError):
        train_baseline("other", train, None, 13, PARAMS)
    with pytest.raises(ValueError):
        train_baseline("tfidf_logreg", train, None, 13, {"typo": 1})


@pytest.mark.parametrize("suffix", ["linear_svm", "logreg"])
def test_linear_models_share_settings_and_use_their_own_thresholds(data, suffix):
    train, held_out = data
    individual = fit(f"tfidf_{suffix}", train, None, 13, {**PARAMS, "C": 2.5})
    relational = fit(f"pairwise_{suffix}", train, pair_frame(train), 13, {**PARAMS, "C": 2.5})
    own_estimator = individual.model.estimator
    pair_estimator = relational.model.estimator
    assert type(own_estimator) is type(pair_estimator)
    assert own_estimator.get_params() == {**pair_estimator.get_params(), "fit_intercept": True}
    assert not pair_estimator.fit_intercept
    assert own_estimator.C == 2.5
    for baseline, offset in (
        (individual, 0),
        (relational, relational.record["calibration"]["offset"]),
    ):
        features = baseline.vectorizer.transform(held_out["text"])
        raw_scores = baseline.model.estimator.decision_function(features)
        np.testing.assert_array_equal(baseline.score(held_out["text"]), raw_scores - offset)
        calibration = baseline.record["calibration"]
        logits = calibration["slope"] * raw_scores + calibration["intercept"]
        np.testing.assert_allclose(baseline.probability(held_out["text"]), 1 / (1 + np.exp(-logits)))
    np.testing.assert_array_equal(relational.model.calibration.probability(np.array([offset])), [0.5])


@pytest.mark.parametrize("name", ["tfidf_logreg", "tfidf_linear_svm", "tfidf_rbf_svm", *PAIRWISE, "tfidf_ensemble"])
def test_calibration_fits_only_fold_training_texts_and_reuses_features(monkeypatch, name):
    train = corpus(4, 1).sort_values("example_id").reset_index(drop=True)
    relational = name in PAIRWISE
    original_vectorizer = training.build_vectorizer
    original_estimator = training.margin_estimator
    seen: list[dict] = []
    rebuilt_groups = []
    pooled: dict[str, dict[str, float]] = {}
    calibrations = []

    def vectorizer_spy(subset, params):
        vectorizer = original_vectorizer(subset, params)
        fit_transform, transform = vectorizer.fit_transform, vectorizer.transform
        event: dict = {
            "groups": set(subset["group_id"]),
            "matrices": [],
            "held_out": [],
        }
        seen.append(event)
        canonical = subset["text"].tolist()

        def inspect_fit(texts):
            assert list(texts) == canonical
            matrix = fit_transform(texts)
            tokens = {token for token in vectorizer.vocabulary_ if token.startswith("group") and " " not in token}
            assert tokens == {f"group{group}" for group in event["groups"]}
            event["features"] = matrix
            event["subset"] = subset
            return matrix

        def inspect_transform(texts):
            event["held_out"].extend(text.split()[0][5:] for text in texts)
            event["held_features"] = transform(texts)
            return event["held_features"]

        vectorizer.fit_transform, vectorizer.transform = inspect_fit, inspect_transform
        return vectorizer

    def estimator_spy(estimator_name, *args):
        estimator = original_estimator(estimator_name, *args)
        estimator_fit = estimator.fit
        decision_function = estimator.decision_function

        def inspect_fit(matrix, labels):
            event = seen[-1]
            features = event["features"]
            subset = event["subset"]
            if relational:
                actual_labels = subset["label"].to_numpy()
                difference = (features[actual_labels == 1] - features[actual_labels == 0]).toarray()
                np.testing.assert_array_equal(matrix.toarray(), np.vstack([difference, -difference]))
                count = len(difference)
                np.testing.assert_array_equal(labels, [1] * count + [-1] * count)
            else:
                assert matrix is features
                np.testing.assert_array_equal(labels, subset["label"])
            event["matrices"].append(matrix)
            return estimator_fit(matrix, labels)

        def inspect_decision(matrix):
            event = seen[-1]
            assert matrix is event["held_features"]
            values = decision_function(matrix)
            held_ids = train.loc[train["group_id"].isin(event["held_out"]), "example_id"]
            pooled.setdefault(estimator_name, {}).update(zip(held_ids, values))
            return values

        estimator.fit = inspect_fit
        if "held_features" in seen[-1]:
            estimator.decision_function = inspect_decision
        return estimator

    def rebuild(subset):
        rebuilt_groups.append(set(subset["group_id"]))
        return pair_frame(subset)

    def calibration_spy(scores, labels):
        calibrations.append(scores.copy())
        np.testing.assert_array_equal(labels, train["label"])
        return ScoreCalibration(scores, labels)

    monkeypatch.setattr(training, "ScoreCalibration", calibration_spy)
    monkeypatch.setattr(training, "build_vectorizer", vectorizer_spy)
    monkeypatch.setattr(training, "margin_estimator", estimator_spy)
    baseline = train_baseline(
        name,
        train,
        pair_frame(train) if relational else None,
        13,
        {**PARAMS, "calibration_folds": 3},
        rebuild if relational else None,
    )
    assert len(seen) == 4
    assert len(calibrations) == (2 if name == "tfidf_ensemble" else 1)
    for scores, held_scores in zip(calibrations, pooled.values()):
        np.testing.assert_array_equal(scores, [held_scores[example_id] for example_id in train["example_id"]])
    held_out_tokens = [group for event in seen[:-1] for group in event["held_out"]]
    assert sorted(held_out_tokens) == sorted(train["group_id"])
    for event in seen[:-1]:
        assert event["groups"] == set(train["group_id"]) - set(event["held_out"])
    assert seen[-1]["groups"] == set(train["group_id"])
    assert not seen[-1]["held_out"]
    if relational:
        assert rebuilt_groups == [event["groups"] for event in seen[:-1]]
    if name == "tfidf_ensemble":
        assert all(len(event["matrices"]) == 2 and event["matrices"][0] is event["matrices"][1] for event in seen)
        features = seen[-1]["features"]
        assert isinstance(baseline.model, SoftVotingModel)
        member_probs = [member.probability(features) for member in baseline.model.members]
        np.testing.assert_allclose(baseline.model.probability(features), np.mean(member_probs, axis=0))
    else:
        assert baseline.record["calibration"]["folds"] == 3


@pytest.mark.parametrize("name", ["tfidf_logreg", "tfidf_linear_svm", "tfidf_rbf_svm", *PAIRWISE])
def test_iteration_limits_are_recorded(data, name):
    train, _ = data
    pairs = pair_frame(train) if name in PAIRWISE else None
    with pytest.warns(ConvergenceWarning):
        baseline = fit(name, train, pairs, 13, {**PARAMS, "lr_max_iter": 1, "svm_max_iter": 1, "rbf_max_iter": 1})
    assert not baseline.record["converged"]
    assert not baseline.record["final_converged"]
    assert baseline.record["fold_converged"] == [False] * 5


def test_small_subsets_and_fewer_groups():
    for size in (170, 2):
        train = corpus(size, 1)
        model = fit("pairwise_linear_svm", train, pair_frame(train), 13, PARAMS)
        assert model.record["calibration"]["folds"] == min(size, 5)
    with pytest.raises(ValueError, match="two training groups"):
        train_baseline("tfidf_logreg", corpus(1, 1), None, 13, PARAMS)


def test_requires_training_split_and_pair_builder(data):
    train, _ = data
    for split in ("validation", "test"):
        with pytest.raises(ValueError, match="only train"):
            train_baseline("tfidf_logreg", train.assign(split=split), None, 13, PARAMS)
    with pytest.raises(ValueError, match="rebuild_pairs"):
        train_baseline("pairwise_logreg", train, pair_frame(train), 13, PARAMS)
    with pytest.raises(ValueError, match="outside the training data"):
        train_baseline("pairwise_logreg", train, pair_frame(train), 13, PARAMS, lambda _: pair_frame(train))


def test_non_positive_calibration_slope_is_recorded_and_has_an_offset():
    calibration = ScoreCalibration(np.array([-2.0, -1.0, 1.0, 2.0]), np.array([1, 1, 0, 0]))
    record = calibration.record()
    assert record["fallback"] == "non_positive_slope"
    assert record["fitted_slope"] < 0 < record["slope"]
    np.testing.assert_allclose(calibration.probability(np.array([record["offset"]])), [0.5])
    train = corpus(4, 1).assign(text="same word")
    model = fit("pairwise_logreg", train, pair_frame(train), 13, PARAMS)
    assert model.record["calibration"]["fallback"] == "non_positive_slope"
    np.testing.assert_array_equal(model.score(["same word"]), [0.0])
    np.testing.assert_array_equal(model.probability(["same word"]), [0.5])


def test_case_is_folded_before_stopword_removal_unless_disabled(data):
    train, _ = data
    train = train.assign(text=np.where(train["label"] == 1, "Que Funny", "Que funny"))
    folded = train_baseline("tfidf_logreg", train, None, 13, None)
    assert set(folded.vectorizer.vocabulary_) == {"funny"}
    assert folded.score(["Funny"])[0] == folded.score(["funny"])[0]
    cased = train_baseline("tfidf_logreg", train, None, 13, {**PARAMS, "lowercase": False})
    assert cased.score(["Funny"])[0] > cased.score(["funny"])[0]

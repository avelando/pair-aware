import sys
from collections import defaultdict
from pathlib import Path

import pytest

from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.matrix import expand

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_configs  # noqa: E402

PAIRED = {"random", "similarity", "real"}
UNPAIRED = {"individual", "balanced"}
SEEDS = [13, 21, 42, 73, 101]


def specs_of(tmp_path, kind):
    path = tmp_path / f"{kind}.yaml"
    path.write_text(build_configs.build(kind))
    return expand(load_campaign(path, ROOT / "configs" / "corpora.yaml"))


def strategies(specs):
    found = defaultdict(set)
    for spec in specs:
        found[spec.corpus, spec.fraction, spec.loss].add(spec.strategy)
    return found


@pytest.fixture
def official(tmp_path):
    return specs_of(tmp_path, "official")


def test_official_transformers_follow_the_matrix(official):
    reduced_loss = build_configs.selection("e2_relation")["reduced_data_loss"]
    dynamic = reduced_loss if reduced_loss in ("margin", "logistic") else "margin"
    full = {
        "ce": UNPAIRED | PAIRED | {"dissimilarity"},
        "margin": set(PAIRED),
        "logistic": set(PAIRED),
        "contrastive": UNPAIRED | PAIRED,
    }
    full[reduced_loss] = full[reduced_loss] | {"dissimilarity"}
    full[dynamic] = full[dynamic] | {"random_dynamic"}
    reduced = {"ce": UNPAIRED | PAIRED, reduced_loss: PAIRED | (UNPAIRED if reduced_loss == "contrastive" else set())}
    expected = {}
    for corpus in ("puntuguese", "fakebr", "imdb_cad", "paradetox"):
        for fraction in (0.1, 0.25, 0.5, 1.0):
            for loss, names in (full if fraction == 1 else reduced).items():
                expected[corpus, fraction, loss] = names
    transformers = [spec for spec in official if spec.is_transformer]
    assert strategies(transformers) == expected
    assert all(
        sorted(spec.seed for spec in transformers if spec.identity() | {"seed": 0} == first.identity() | {"seed": 0})
        == SEEDS
        for first in transformers
        if first.seed == SEEDS[0]
    )


def test_official_traditional_models_follow_the_matrix(official):
    found = defaultdict(set)
    for spec in official:
        if not spec.is_transformer:
            found[spec.corpus, spec.fraction, spec.model].add(spec.strategy)
    expected = {
        (corpus, fraction, model): PAIRED if model.startswith("pairwise_") else {"individual"}
        for corpus in build_configs.CORPORA
        for fraction in (0.1, 0.25, 0.5, 1.0)
        for model in (*build_configs.CONVENTIONAL.values(), *build_configs.RELATIONAL.values())
    }
    assert found == expected


def test_settings_come_from_the_selection(official):
    e1 = build_configs.selection("e1_models")
    relation = build_configs.chosen(build_configs.selection("e2_relation"))
    rates = build_configs.chosen(e1)
    traditional = build_configs.chosen(build_configs.selection("e4_traditional"))
    for spec in official:
        if spec.is_transformer:
            assert spec.model == e1["models"][spec.corpus]
            assert spec.settings["learning_rate"] == rates[spec.corpus, spec.model, "ce"]["learning_rate"]
            expected = {} if spec.loss == "ce" else relation[spec.corpus, spec.model, spec.loss]
        else:
            family = spec.model.removeprefix("tfidf_").removeprefix("pairwise_")
            expected = traditional[spec.corpus, family, family]
        for name, value in expected.items():
            actual = spec.settings[name]
            assert (list(actual) if isinstance(value, list) else actual) == value


def test_conditions_are_comparable_within_a_corpus(official):
    varying = {"strategy", "seed", "objective", "relation_weight", "margin", "temperature"}
    shared = defaultdict(set)
    for spec in official:
        assert spec.configuration.endswith("-selected")
        if spec.is_transformer:
            shared[spec.corpus].add(str({key: value for key, value in spec.settings.items() if key not in varying}))
    assert all(len(values) == 1 for values in shared.values())


def test_external_evaluation_belongs_to_imdb_cad(official):
    assert all(bool(spec.external) == (spec.corpus == "imdb_cad") for spec in official)


def test_controls_use_exploratory_seeds_and_no_external_evaluation(tmp_path):
    specs = specs_of(tmp_path, "controls")
    assert {spec.seed for spec in specs} == {7, 11}
    assert not any(spec.external for spec in specs)
    assert {spec.strategy for spec in specs} == {"balanced", "random_dynamic", "dissimilarity"}


def test_committed_official_configuration_matches_the_selection():
    path = ROOT / "configs" / "official.yaml"
    if path.exists():
        assert path.read_text() == build_configs.build("official")

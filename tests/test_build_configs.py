import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.matrix import expand
from pair_aware.training import TrainingConfig
from pair_aware.training.loop import updates_per_epoch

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


def test_committed_configurations_match_the_selection():
    frozen = (*build_configs.SUPPLEMENTARY, build_configs.PORTUGUESE, build_configs.CLOSENESS)
    names = {"official": "official.yaml"} | {name: f"supplementary/{name}.yaml" for name in frozen}
    for kind, name in names.items():
        assert (ROOT / "configs" / name).read_text() == build_configs.build(kind)


def outline(specs):
    transformers = [spec for spec in specs if spec.is_transformer]
    return (
        len(transformers),
        {spec.corpus for spec in transformers},
        {spec.fraction for spec in transformers},
        {(spec.loss, spec.strategy) for spec in transformers},
    )


def test_supplementary_campaigns_have_the_approved_conditions(tmp_path):
    corpora, both = set(build_configs.CORPORA), UNPAIRED | PAIRED
    scarce = {(loss, name) for loss in ("margin", "logistic") for name in ("random", "real")}
    more = {(loss, name) for loss in ("ce", "contrastive") for name in both}
    more |= {(loss, name) for loss in ("margin", "logistic") for name in PAIRED}
    equal = {("ce", "individual"), ("ce", "balanced"), ("ce", "real"), ("margin", "real")}
    neutral = equal | {("ce", "random")}
    expected = {
        "s1_scarce_ranking": (240, corpora, {0.1, 0.25, 0.5}, scarce),
        "s2_fakebr_neutralized": (50, set(build_configs.VARIANTS), {1.0}, neutral),
        "s3_more_seeds": (320, corpora, {1.0}, more),
        "s4_equal_updates": (160, corpora, {0.1, 0.25}, equal),
    }
    assert {name: outline(specs_of(tmp_path, name)) for name in build_configs.SUPPLEMENTARY} == expected


def test_supplementary_runs_differ_from_the_official_ones_only_where_intended(tmp_path, official):
    known = {(s.corpus, s.model, s.strategy, s.loss, s.fraction): s.settings for s in official}
    identities = {spec.fit_id for spec in official}
    for name in build_configs.SUPPLEMENTARY:
        specs = specs_of(tmp_path, name)
        assert not identities & {spec.fit_id for spec in specs}
        identities |= {spec.fit_id for spec in specs}
        assert {spec.seed for spec in specs} == ({103, 107, 109, 113, 127} if name == "s3_more_seeds" else set(SEEDS))
        for spec in specs:
            corpus = "fakebr" if spec.corpus in build_configs.VARIANTS else spec.corpus
            fraction = (
                1.0 if (corpus, spec.model, spec.strategy, spec.loss, spec.fraction) not in known else spec.fraction
            )
            changed = {"seed"} | ({"updates"} if name == "s4_equal_updates" else set())
            reference = known[corpus, spec.model, spec.strategy, spec.loss, fraction]
            assert {k: v for k, v in spec.settings.items() if k not in changed} == {
                k: v for k, v in reference.items() if k not in changed
            }


def test_new_external_sets_are_evaluated_only_with_the_new_seeds(tmp_path, official):
    def external(specs):
        return {spec.corpus: tuple(name for name, _ in spec.external) for spec in specs if spec.external}

    assert external(specs_of(tmp_path, "s3_more_seeds")) == {
        "imdb_cad": ("imdb_contrast", "amazon_polarity"),
        "paradetox": ("civil_comments",),
    }
    for specs in (official, specs_of(tmp_path, "s1_scarce_ranking"), specs_of(tmp_path, "s4_equal_updates")):
        assert external(specs) == {"imdb_cad": ("imdb_contrast",)}


def test_fixed_updates_equal_those_of_the_full_training_set(tmp_path):
    for spec in specs_of(tmp_path, "s4_equal_updates"):
        config = TrainingConfig(**spec.settings)
        texts = build_configs.TRAINING_TEXTS[spec.corpus]
        assert config.updates == config.epochs * updates_per_epoch(texts, config)


@pytest.mark.parametrize("corpus", build_configs.CORPORA)
def test_training_sizes_equal_the_prepared_corpora(corpus):
    path = ROOT / "data" / "development" / corpus / "train.jsonl"
    if not path.is_file():
        pytest.skip("Prepared corpora are not available")
    assert len(path.read_text(encoding="utf-8").splitlines()) == build_configs.TRAINING_TEXTS[corpus]


def test_close_and_distant_halves_use_the_official_settings(tmp_path, official):
    known = {(s.corpus, s.strategy, s.loss): s.settings for s in official if s.is_transformer and s.fraction == 1}
    specs = specs_of(tmp_path, build_configs.CLOSENESS)
    assert len(specs) == 300 and not any(spec.external for spec in specs)
    assert {(spec.loss, spec.strategy) for spec in specs} == {
        ("ce", "individual"),
        ("ce", "random"),
        ("ce", "real"),
        ("margin", "random"),
        ("margin", "real"),
    }
    for spec in specs:
        corpus, half = spec.corpus.rsplit("_", 1)
        assert half in build_configs.HALVES
        assert spec.settings | {"seed": 0} == known[corpus, spec.strategy, spec.loss] | {"seed": 0}


def test_matched_partners_use_the_official_settings(tmp_path, official):
    known = {(s.corpus, s.model, s.loss): s.settings for s in official if s.strategy == "real" and s.fraction == 1}
    specs = specs_of(tmp_path, build_configs.MATCHED)
    assert len(specs) == 22 and {(spec.corpus, spec.strategy) for spec in specs} == {("fakebr", "matched")}
    for spec in specs:
        expected = known["fakebr", spec.model, spec.loss]
        changed = {name for name in expected if spec.settings[name] != expected[name]}
        assert spec.settings.keys() == expected.keys() and changed <= {"strategy", "seed"}


def test_portuguese_pairs_use_their_own_selection_and_evaluation(tmp_path):
    specs = specs_of(tmp_path, build_configs.PORTUGUESE)
    transformers = [spec for spec in specs if spec.is_transformer]
    assert len(transformers) == 280 and {spec.corpus for spec in specs} == set(build_configs.PORTUGUESE_PAIRS)
    strategies = {
        loss: {spec.strategy for spec in transformers if spec.loss == loss}
        for loss in {spec.loss for spec in transformers}
    }
    both = UNPAIRED | PAIRED
    assert strategies == {"ce": both | {"dissimilarity"}, "margin": PAIRED, "contrastive": both}
    models = build_configs.selection("p1_models")
    rates = build_configs.shared_rates(models)
    relation = build_configs.chosen(build_configs.selection("p1_relation"))
    for spec in transformers:
        model = models["models"][spec.corpus]
        expected = dict(rates[spec.corpus, model, "ce"])
        if spec.loss != "ce":
            expected |= relation[spec.corpus, model, spec.loss]
        assert spec.model == model and expected.items() <= spec.settings.items()
    assert {(spec.corpus, tuple(spec.external)) for spec in transformers} == {
        ("multiblimp_pt", ()),
        ("porsimplessent", (("museum_pt", "pt"),)),
    }


def test_reproduction_differs_between_conditions_only_in_strategy_and_loss():
    path = ROOT / "configs" / "supplementary" / "p3_paircfr.yaml"
    specs = expand(load_campaign(path, ROOT / "configs" / "corpora.yaml"))
    seeds = {
        (spec.loss, spec.strategy): {other.seed for other in specs if (other.loss, other.strategy) == key}
        for spec in specs
        for key in [(spec.loss, spec.strategy)]
    }
    original = set(json.loads(build_configs.ALL_SEEDS))
    assert len(specs) == 160 and {spec.corpus for spec in specs} == {"imdb_cad"}
    assert all(len(found) == (30 if loss == "contrastive" else 10) for (loss, _), found in seeds.items())
    assert all(original <= found for found in seeds.values())
    varying = {"strategy", "seed", "objective", "ce_weight", "relation_weight", "temperature", "contrast_set"}
    assert len({str({k: v for k, v in spec.settings.items() if k not in varying}) for spec in specs}) == 1
    settings = next(spec.settings for spec in specs if spec.loss == "contrastive")
    assert settings["ce_weight"] + settings["relation_weight"] == 1
    assert (settings["selection"], settings["patience"], settings["contrast_set"]) == ("loss", 5, "opposite")
    assert "contrast_set" not in next(spec.settings for spec in specs if spec.loss == "ce")


def test_optional_settings_do_not_change_earlier_runs(official):
    absent = {"updates", "contrast_set", "selection", "patience"}
    assert all(not absent & set(spec.settings) for spec in official if spec.is_transformer)

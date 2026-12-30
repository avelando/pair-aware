import re
from dataclasses import dataclass
from pathlib import Path

from pair_aware.baselines import CONVENTIONAL, PAIRWISE
from pair_aware.data.config import known_corpora
from pair_aware.experiments.errors import ConfigError
from pair_aware.experiments.fields import (
    BASELINE_FIELDS,
    OBJECTIVE_FIELDS,
    TRAINING_FIELDS,
    check_keys,
    check_list,
    convert,
    typed,
)
from pair_aware.experiments.yamlfile import read_yaml

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
CORPUS_KEYS = ("external",)


@dataclass(frozen=True)
class Corpus:
    name: str
    language: str
    lowercase: bool
    external: tuple[tuple[str, str], ...]
    settings: dict


@dataclass(frozen=True)
class Model:
    alias: str
    corpora: tuple[str, ...]
    baseline: str | None = None
    name: str | None = None
    revision: str | None = None
    params: dict | None = None


@dataclass(frozen=True)
class Grid:
    corpora: tuple[str, ...]
    models: tuple[str, ...]
    conditions: tuple[tuple[str, str], ...]
    fractions: tuple[float, ...]
    seeds: tuple[int, ...]
    overrides: dict


@dataclass(frozen=True)
class Campaign:
    name: str
    corpora: dict[str, Corpus]
    models: dict[str, Model]
    defaults: dict
    objectives: dict
    grids: tuple[Grid, ...]


def check_name(value: object, where: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ConfigError(f"{where} is not a valid name: {value!r}")
    return value


def known_language(known: dict, corpus: str) -> str:
    check_name(corpus, "corpus")
    if corpus not in known:
        raise ConfigError(f"Unknown corpus: {corpus}")
    return known[corpus]["language"]


def external_targets(name: str, names: object, known: dict) -> tuple[tuple[str, str], ...]:
    if names == []:
        return ()
    targets = []
    for external in check_list(names, f"corpora.{name}.external", str):
        language = known_language(known, external)
        if known[external].get("evaluation_for") != name:
            raise ConfigError(f"{external} is not an evaluation corpus for {name}")
        targets.append((external, language))
    return tuple(targets)


def parse_corpus(name: str, entry: object, known: dict) -> Corpus:
    where = f"corpora.{name}"
    language = known_language(known, name)
    if "evaluation_for" in known[name]:
        raise ConfigError(f"{name} is for evaluation only")
    entry = check_keys(entry, where, required=("max_length",), optional=(*CORPUS_KEYS, *TRAINING_FIELDS))
    settings = {key: value for key, value in entry.items() if key in TRAINING_FIELDS}
    return Corpus(
        name=name,
        language=language,
        lowercase=convert(known[name].get("lowercase_input", False), bool, f"corpora.yaml:{name}.lowercase_input"),
        external=external_targets(name, entry.get("external", []), known),
        settings=typed(settings, TRAINING_FIELDS, where),
    )


def parse_model(alias: str, entry: object, corpora: dict) -> Model:
    where = f"models.{check_name(alias, 'model alias')}"
    if not isinstance(entry, dict):
        raise ConfigError(f"{where} must be a mapping")
    if "baseline" in entry:
        check_keys(entry, where, required=("baseline", "corpora"), optional=("params",))
    else:
        check_keys(entry, where, required=("name", "revision", "corpora"))
    applies = tuple(check_list(entry["corpora"], f"{where}.corpora", str))
    if set(applies) - set(corpora):
        raise ConfigError(f"{where}.corpora names corpora that are not configured")
    if "baseline" not in entry:
        return Model(
            alias,
            applies,
            name=convert(entry["name"], str, f"{where}.name"),
            revision=convert(entry["revision"], str, f"{where}.revision"),
        )
    if entry["baseline"] not in (*CONVENTIONAL, *PAIRWISE):
        raise ConfigError(f"{where}: unknown baseline {entry['baseline']}")
    params = typed(entry.get("params", {}), BASELINE_FIELDS, f"{where}.params")
    return Model(alias, applies, baseline=entry["baseline"], params=params)


def parse_objective(name: str, entry: object) -> dict:
    if name in ("none", "pairwise"):
        raise ConfigError(f"{name} is reserved for baselines")
    check_keys(
        entry, f"objectives.{check_name(name, 'objective')}", required=("objective",), optional=tuple(OBJECTIVE_FIELDS)
    )
    return typed(entry, OBJECTIVE_FIELDS, f"objectives.{name}")


def parse_condition(entry: object, where: str) -> tuple[str, str]:
    entry = check_keys(entry, where, required=("strategy", "loss"))
    return convert(entry["strategy"], str, where), convert(entry["loss"], str, where)


def parse_overrides(entry: object, where: str) -> dict:
    if entry is None:
        return {None: {}}
    if not isinstance(entry, dict) or not entry:
        raise ConfigError(f"{where} must be a non-empty mapping of named variants")
    for name, values in entry.items():
        check_name(name, where)
        check_keys(values, f"{where}.{name}", optional=(*TRAINING_FIELDS, *BASELINE_FIELDS))
    return entry


def check_members(values: list, known: dict, where: str) -> tuple:
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(f"{where} names unknown entries: {unknown}")
    return tuple(values)


def parse_grid(index: int, entry: object, seeds: tuple, corpora: dict, models: dict) -> Grid:
    where = f"grids[{index}]"
    entry = check_keys(
        entry, where, required=("corpora", "models", "conditions"), optional=("fractions", "seeds", "overrides")
    )
    if not isinstance(entry["conditions"], list) or not entry["conditions"]:
        raise ConfigError(f"{where}.conditions must be a non-empty list")
    return Grid(
        corpora=check_members(check_list(entry["corpora"], f"{where}.corpora", str), corpora, where),
        models=check_members(check_list(entry["models"], f"{where}.models", str), models, where),
        conditions=tuple(parse_condition(item, f"{where}.conditions") for item in entry["conditions"]),
        fractions=tuple(check_list(entry.get("fractions", [1.0]), f"{where}.fractions", float)),
        seeds=tuple(check_list(entry["seeds"], f"{where}.seeds", int)) if "seeds" in entry else seeds,
        overrides=parse_overrides(entry.get("overrides"), f"{where}.overrides"),
    )


def parse_section(document: dict, key: str) -> dict:
    value = document.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f"{key} must be a mapping")
    return value


def load_campaign(path: Path, corpora_config: Path) -> Campaign:
    known = known_corpora(read_yaml(corpora_config))
    document = check_keys(
        read_yaml(path),
        "configuration",
        required=("name", "seeds", "corpora", "models", "grids"),
        optional=("defaults", "objectives"),
    )
    seeds = tuple(check_list(document["seeds"], "seeds", int))
    corpora = {name: parse_corpus(name, entry, known) for name, entry in parse_section(document, "corpora").items()}
    models = {name: parse_model(name, entry, corpora) for name, entry in parse_section(document, "models").items()}
    objectives = {name: parse_objective(name, entry) for name, entry in parse_section(document, "objectives").items()}
    if not isinstance(document["grids"], list) or not document["grids"]:
        raise ConfigError("grids must be a non-empty list")
    grids = tuple(parse_grid(index, entry, seeds, corpora, models) for index, entry in enumerate(document["grids"]))
    return Campaign(
        name=check_name(document["name"], "name"),
        corpora=corpora,
        models=models,
        defaults=typed(parse_section(document, "defaults"), TRAINING_FIELDS, "defaults"),
        objectives=objectives,
        grids=grids,
    )

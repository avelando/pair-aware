from dataclasses import asdict, dataclass
from itertools import product

from pair_aware.baselines import CONVENTIONAL, PAIRWISE
from pair_aware.baselines.parameters import resolve_parameters
from pair_aware.baselines.train import SEED_DEPENDENT
from pair_aware.experiments.config import Campaign, Corpus, Grid, Model
from pair_aware.experiments.errors import ConfigError
from pair_aware.experiments.fields import BASELINE_FIELDS, TRAINING_FIELDS, typed
from pair_aware.experiments.hashing import value_sha256
from pair_aware.pairing import ASSIGNMENT_STRATEGIES, DEFAULT_ENCODER, DEFAULT_ENCODER_REVISION, PAIR_STRATEGIES
from pair_aware.results.layout import CONDITION_FIELDS
from pair_aware.training import TrainingConfig
from pair_aware.training.config import OPTIONAL_SETTINGS


@dataclass(frozen=True)
class RunSpec:
    corpus: str
    language: str
    model: str
    strategy: str
    loss: str
    configuration: str
    seed: int
    fraction: float
    lowercase: bool
    external: tuple[tuple[str, str], ...]
    baseline: str | None
    settings: dict

    @property
    def is_transformer(self) -> bool:
        return self.baseline is None

    @property
    def seed_dependent(self) -> bool:
        if self.is_transformer or self.baseline in SEED_DEPENDENT:
            return True
        return self.strategy in ("random", "random_dynamic") or self.fraction < 1

    @property
    def fit_id(self) -> str:
        return value_sha256(self.identity())

    def identity(self, corpus: str | None = None, language: str | None = None) -> dict:
        return {
            "corpus": corpus or self.corpus,
            "language": language or self.language,
            "model": self.model,
            "strategy": self.strategy,
            "loss": self.loss,
            "configuration": self.configuration,
            "seed": self.seed,
        }

    def resolved(self) -> dict:
        values = {
            "identity": self.identity(),
            "fraction": self.fraction,
            "lowercase_input": self.lowercase,
            "baseline": self.baseline,
            "settings": self.settings,
        }
        if self.strategy in ASSIGNMENT_STRATEGIES:
            values["encoder"] = {"name": DEFAULT_ENCODER, "revision": DEFAULT_ENCODER_REVISION}
        return values


def fraction_label(fraction: float) -> str:
    if not 0 < fraction <= 1:
        raise ConfigError(f"fraction must be in (0, 1]: {fraction}")
    if fraction == 1:
        return "full"
    percent = round(fraction * 100)
    if abs(percent - fraction * 100) > 1e-9:
        raise ConfigError(f"fraction must be a whole number of percent: {fraction}")
    return f"fraction_{percent:03d}"


def configuration_name(fraction: float, variant: str | None) -> str:
    label = fraction_label(fraction)
    return label if variant is None else f"{label}-{variant}"


def baseline_settings(model: Model, strategy: str, loss: str, override: dict) -> dict:
    if model.baseline in CONVENTIONAL and (strategy, loss) != ("individual", "none"):
        raise ConfigError(f"{model.alias} only supports strategy individual with loss none, got {strategy}/{loss}")
    if model.baseline in PAIRWISE and (strategy not in PAIR_STRATEGIES or loss != "pairwise"):
        raise ConfigError(f"{model.alias} needs a pair strategy with loss pairwise, got {strategy}/{loss}")
    params = {**(model.params or {}), **typed(override, BASELINE_FIELDS, f"override of {model.alias}")}
    return resolve_parameters(params)


def transformer_settings(
    campaign: Campaign, corpus: Corpus, model: Model, strategy: str, loss: str, seed: int, override: dict
) -> dict:
    if model.name is None or model.revision is None:
        raise ConfigError(f"{model.alias} has no model name or revision")
    if loss not in campaign.objectives:
        raise ConfigError(f"{model.alias} needs a loss defined under objectives, got {loss}")
    values = {
        **campaign.defaults,
        **corpus.settings,
        **campaign.objectives[loss],
        **typed(override, TRAINING_FIELDS, f"override of {model.alias}"),
    }
    try:
        config = TrainingConfig(model=model.name, revision=model.revision, strategy=strategy, seed=seed, **values)
    except ValueError as error:
        raise ConfigError(f"{model.alias} {strategy}/{loss}: {error}") from error
    return {name: value for name, value in asdict(config).items() if value is not None or name not in OPTIONAL_SETTINGS}


def build_spec(
    campaign: Campaign,
    corpus: Corpus,
    model: Model,
    condition: tuple[str, str],
    fraction: float,
    variant: str | None,
    override: dict,
    seed: int,
) -> RunSpec:
    strategy, loss = condition
    if model.baseline is None:
        settings = transformer_settings(campaign, corpus, model, strategy, loss, seed, override)
    else:
        settings = baseline_settings(model, strategy, loss, override)
    return RunSpec(
        corpus=corpus.name,
        language=corpus.language,
        model=model.alias,
        strategy=strategy,
        loss=loss,
        configuration=configuration_name(fraction, variant),
        seed=seed,
        fraction=fraction,
        lowercase=corpus.lowercase,
        external=corpus.external,
        baseline=model.baseline,
        settings=settings,
    )


def check_applicability(campaign: Campaign, grid: Grid) -> None:
    for alias in grid.models:
        if not set(grid.corpora) & set(campaign.models[alias].corpora):
            raise ConfigError(f"{alias} applies to none of the corpora of its grid")


def expand_grid(campaign: Campaign, grid: Grid) -> list[RunSpec]:
    check_applicability(campaign, grid)
    combinations = product(
        grid.corpora, grid.models, grid.conditions, grid.fractions, grid.overrides.items(), grid.seeds
    )
    specs = []
    for corpus, alias, condition, fraction, (variant, override), seed in combinations:
        model = campaign.models[alias]
        if corpus not in model.corpora:
            continue
        spec = build_spec(campaign, campaign.corpora[corpus], model, condition, fraction, variant, override, seed)
        if spec.seed_dependent or seed == grid.seeds[0]:
            specs.append(spec)
    return specs


def check_unique(specs: list[RunSpec]) -> None:
    seen = set()
    for spec in specs:
        for corpus, language in ((spec.corpus, spec.language), *spec.external):
            identity = tuple(spec.identity(corpus, language).values())
            if identity in seen:
                raise ConfigError(f"Duplicate run identity: {'/'.join(map(str, identity))}")
            seen.add(identity)


def expand(campaign: Campaign) -> list[RunSpec]:
    specs = []
    deterministic: dict[tuple, dict] = {}
    for grid in campaign.grids:
        for spec in expand_grid(campaign, grid):
            if not spec.seed_dependent:
                identity = spec.identity()
                key = tuple(identity[name] for name in CONDITION_FIELDS)
                if key in deterministic:
                    if deterministic[key] != spec.settings:
                        raise ConfigError(f"Conflicting deterministic settings for {'/'.join(key)}; name each variant")
                    continue
                deterministic[key] = spec.settings
            specs.append(spec)
    check_unique(specs)
    return specs


def used_corpora(specs: list[RunSpec]) -> list[str]:
    names = {spec.corpus for spec in specs}
    names.update(external for spec in specs for external, _ in spec.external)
    return sorted(names)

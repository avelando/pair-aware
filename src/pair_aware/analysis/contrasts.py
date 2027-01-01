from dataclasses import dataclass
from typing import NamedTuple

PAIRED = ("random", "similarity", "real")
LOSSES = ("ce", "margin", "logistic", "contrastive")
RELATIONAL = ("margin", "logistic", "contrastive")
REDUCED = (10, 25, 50)
FULL = 100
CURVE = 0
TRANSFORMER = "transformer"
LINEAR = {"tfidf_linear_svm": "pairwise_linear_svm", "tfidf_logreg": "pairwise_logreg"}


class Condition(NamedTuple):
    model: str
    strategy: str
    loss: str
    fraction: int


Pair = tuple[Condition, Condition]


@dataclass(frozen=True)
class Contrast:
    family: str
    name: str
    plus: tuple[Pair, ...]
    minus: tuple[Pair, ...] = ()

    @property
    def conditions(self) -> set[Condition]:
        return {condition for pair in (*self.plus, *self.minus) for condition in pair}


def neural(strategy: str, loss: str, fraction: int = FULL) -> Condition:
    return Condition(TRANSFORMER, strategy, loss, fraction)


def against_individual(loss: str, fraction: int) -> tuple[Pair, ...]:
    return tuple((neural(name, loss, fraction), neural("individual", loss, fraction)) for name in PAIRED)


def primary(losses: tuple[str, ...] = LOSSES) -> list[Contrast]:
    label = "all losses" if losses == LOSSES else ", ".join(losses)
    contrasts = [
        Contrast(
            "H0",
            f"paired, {label} - individual ce",
            tuple((neural(name, loss), neural("individual", "ce")) for loss in losses for name in PAIRED),
        ),
        Contrast("H1", "balanced - individual, ce", ((neural("balanced", "ce"), neural("individual", "ce")),)),
        Contrast(
            "H2", "paired - balanced, ce", tuple((neural(name, "ce"), neural("balanced", "ce")) for name in PAIRED)
        ),
    ]
    for family, other in (("H3a", "random"), ("H3b", "similarity")):
        pairs = tuple((neural("real", loss), neural(other, loss)) for loss in losses)
        contrasts.append(Contrast(family, f"real - {other}, {label}", pairs))
    for loss in (name for name in RELATIONAL if name in losses):
        pairs = tuple((neural(name, loss), neural(name, "ce")) for name in PAIRED)
        contrasts.append(Contrast("H4", f"{loss} - ce, paired", pairs))
    for loss in ("ce", "contrastive"):
        contrasts.append(
            Contrast(
                "H5",
                f"(paired - individual, {loss}) at 10% - at 100%",
                against_individual(loss, 10),
                against_individual(loss, FULL),
            )
        )
    return contrasts


def single(name: str, first: Condition, second: Condition) -> Contrast:
    return Contrast("secondary", name, ((first, second),))


def full_data() -> list[Contrast]:
    contrasts = [
        single(f"{name} - balanced, ce", neural(name, "ce"), neural("balanced", "ce"))
        for name in (*PAIRED, "dissimilarity")
    ]
    for loss in LOSSES:
        for other in ("random", "similarity"):
            contrasts.append(single(f"real - {other}, {loss}", neural("real", loss), neural(other, loss)))
    for loss in ("ce", "contrastive"):
        contrasts.append(
            single(f"dissimilarity - random, {loss}", neural("dissimilarity", loss), neural("random", loss))
        )
    contrasts.append(
        single("random_dynamic - random, margin", neural("random_dynamic", "margin"), neural("random", "margin"))
    )
    for loss in RELATIONAL:
        names = ("individual", "balanced", *PAIRED) if loss == "contrastive" else PAIRED
        contrasts += [single(f"{loss} - ce, {name}", neural(name, loss), neural(name, "ce")) for name in names]
        contrasts.append(
            Contrast(
                "secondary",
                f"(real - random, {loss}) - (real - random, ce)",
                ((neural("real", loss), neural("random", loss)),),
                ((neural("real", "ce"), neural("random", "ce")),),
            )
        )
    return contrasts


def data_amount() -> list[Contrast]:
    contrasts = []
    for fraction in (*REDUCED, CURVE):
        label = "area under the curve" if fraction == CURVE else f"{fraction}%"
        for loss in ("ce", "contrastive"):
            contrasts += [
                Contrast("secondary", f"paired - individual, {loss}, {label}", against_individual(loss, fraction)),
                single(
                    f"balanced - individual, {loss}, {label}",
                    neural("balanced", loss, fraction),
                    neural("individual", loss, fraction),
                ),
                single(
                    f"real - random, {loss}, {label}",
                    neural("real", loss, fraction),
                    neural("random", loss, fraction),
                ),
            ]
        contrasts.append(
            Contrast(
                "secondary",
                f"contrastive - ce, paired, {label}",
                tuple((neural(name, "contrastive", fraction), neural(name, "ce", fraction)) for name in PAIRED),
            )
        )
    for fraction in (25, 50):
        contrasts += [
            Contrast(
                "secondary",
                f"(paired - individual, {loss}) at {fraction}% - at 100%",
                against_individual(loss, fraction),
                against_individual(loss, FULL),
            )
            for loss in ("ce", "contrastive")
        ]
    return contrasts


def linear_models() -> list[Contrast]:
    contrasts = []
    for fraction in (*REDUCED, FULL, CURVE):
        label = "area under the curve" if fraction == CURVE else f"{fraction}%"
        for individual, relational in LINEAR.items():
            reference = Condition(individual, "individual", "none", fraction)
            contrasts += [
                single(
                    f"{relational} {name} - {individual}, {label}",
                    Condition(relational, name, "pairwise", fraction),
                    reference,
                )
                for name in PAIRED
            ]
    return contrasts


def secondary() -> list[Contrast]:
    return [*full_data(), *data_amount(), *linear_models()]

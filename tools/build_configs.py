import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPORA: dict[str, dict] = {
    "puntuguese": {"max_length": 128},
    "fakebr": {"max_length": 512},
    "imdb_cad": {"max_length": 512, "external": "[imdb_contrast]"},
    "paradetox": {"max_length": 128},
}
PORTUGUESE_PAIRS: dict[str, dict] = {
    "multiblimp_pt": {"max_length": 128},
    "porsimplessent": {"max_length": 128, "external": "[museum_pt]"},
}
KNOWN = CORPORA | PORTUGUESE_PAIRS
ENCODERS = {
    "bertimbau-base": ("neuralmind/bert-base-portuguese-cased", "94d69c95f98f7d5b2a8700c420230ae10def0baa"),
    "bertimbau-large": ("neuralmind/bert-large-portuguese-cased", "aa302f6ea73b759f7df9cad58bd272127b67ec28"),
    "bert-base": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
}
OBJECTIVES = ("ce", "margin", "logistic", "contrastive")
RANKING = ("margin", "logistic")
PAIRED = ("random", "similarity", "real")
UNPAIRED = ("individual", "balanced")
CONVENTIONAL = {
    "logreg": "tfidf_logreg",
    "linear_svm": "tfidf_linear_svm",
    "rbf_svm": "tfidf_rbf_svm",
    "random_forest": "tfidf_random_forest",
    "ensemble": "tfidf_ensemble",
}
RELATIONAL = {"logreg": "pairwise_logreg", "linear_svm": "pairwise_linear_svm"}
REDUCED = "[0.1, 0.25, 0.5]"
ALL_FRACTIONS = "[0.1, 0.25, 0.5, 1.0]"
EPOCHS, TEXTS_PER_BATCH = 5, 16
TRAINING_TEXTS = {"puntuguese": 3962, "fakebr": 5058, "imdb_cad": 3406, "paradetox": 16496}
OFFICIAL_SEEDS = "[13, 21, 42, 73, 101]"
NEW_SEEDS = "[103, 107, 109, 113, 127]"
ALL_SEEDS = "[13, 21, 42, 73, 101, 103, 107, 109, 113, 127]"
VARIANTS = ("fakebr_neutralized", "fakebr_unpunctuated")
NEW_EXTERNAL = {"imdb_cad": "[imdb_contrast, amazon_polarity]", "paradetox": "[civil_comments]"}
SUPPLEMENTARY = ("s1_scarce_ranking", "s2_fakebr_neutralized", "s3_more_seeds", "s4_equal_updates")
PORTUGUESE, CLOSENESS, MATCHED = "p1_portuguese_pairs", "p2_pair_closeness", "p2_matched_partner"
HALVED = ("puntuguese", "imdb_cad", "paradetox")
HALVES = ("closest", "farthest")


def selection(name: str) -> dict:
    return json.loads((ROOT / "docs" / "selection" / f"{name}.json").read_text())


def chosen(document: dict) -> dict[tuple[str, str, str], dict]:
    return {(item["corpus"], item["model"], item["family"]): item["values"] for item in document["settings"]}


def flow(values: dict) -> str:
    return "{" + ", ".join(f"{key}: {json.dumps(value).replace(chr(34), '')}" for key, value in values.items()) + "}"


def official_conditions(reduced_loss: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    dynamic = reduced_loss if reduced_loss in RANKING else "margin"
    full = {
        "ce": [*UNPAIRED, *PAIRED, "dissimilarity"],
        "margin": [*PAIRED],
        "logistic": [*PAIRED],
        "contrastive": [*UNPAIRED, *PAIRED],
    }
    full[reduced_loss].append("dissimilarity")
    full[dynamic].append("random_dynamic")
    reduced = {"ce": [*UNPAIRED, *PAIRED], reduced_loss: [*PAIRED]}
    if reduced_loss == "contrastive":
        reduced[reduced_loss] = [*UNPAIRED, *PAIRED]
    return full, reduced


def control_conditions(reduced_loss: str) -> dict[str, list[str]]:
    dynamic = reduced_loss if reduced_loss in RANKING else "margin"
    conditions: dict[str, list[str]] = {"ce": ["balanced", "dissimilarity"], "contrastive": ["balanced"]}
    conditions.setdefault(reduced_loss, []).append("dissimilarity")
    conditions.setdefault(dynamic, []).append("random_dynamic")
    return conditions


def full_updates(corpus: str) -> int:
    return EPOCHS * math.ceil(TRAINING_TEXTS[corpus] / TEXTS_PER_BATCH)


def grid(
    corpus: str,
    models: list[str],
    conditions: list[tuple[str, str]],
    values: dict,
    fractions: str,
    variant: str = "selected",
) -> list[str]:
    return [
        f"  - corpora: [{corpus}]",
        f"    models: [{', '.join(models)}]",
        f"    fractions: {fractions}",
        "    conditions:",
        *(f"      - {{strategy: {strategy}, loss: {loss}}}" for strategy, loss in conditions),
        "    overrides:",
        f"      {variant}: {flow(values)}",
    ]


def transformer_grids(
    models: dict,
    relation: dict,
    conditions: dict[str, list[str]],
    fractions: str,
    corpora: tuple[str, ...] = tuple(CORPORA),
    fixed_updates: bool = False,
) -> list[str]:
    lines = []
    for corpus in corpora:
        model = models[corpus]
        for loss in OBJECTIVES:
            if strategies := conditions.get(loss):
                values = relation[corpus, model, loss] if loss != "ce" else {}
                pairs = [(name, loss) for name in strategies]
                if fixed_updates:
                    values = {**values, "updates": full_updates(corpus)}
                variant = "selected_full_updates" if fixed_updates else "selected"
                lines += grid(corpus, [model], pairs, values, fractions, variant)
    return lines


def traditional_grids(
    settings: dict, corpora: tuple[str, ...] = tuple(CORPORA), fractions: str = ALL_FRACTIONS
) -> list[str]:
    lines = []
    for corpus in corpora:
        for family, model in CONVENTIONAL.items():
            values = settings[corpus, family, family]
            lines += grid(corpus, [model], [("individual", "none")], values, fractions)
            if family in RELATIONAL:
                conditions = [(strategy, "pairwise") for strategy in PAIRED]
                lines += grid(corpus, [RELATIONAL[family]], conditions, values, fractions)
    return lines


def header(
    name: str, seeds: str, models: dict, rates: dict, external: bool, corpora: tuple[str, ...] = tuple(CORPORA)
) -> list[str]:
    lines = [f"name: {name}", f"seeds: {seeds}", "corpora:"]
    for corpus in corpora:
        values = {key: value for key, value in KNOWN[corpus].items() if external or key != "external"}
        rate = rates[corpus, models[corpus], "ce"]["learning_rate"]
        lines.append(f"  {corpus}: {flow({**values, 'learning_rate': f'{rate:.1e}'})}")
    lines.append("models:")
    for alias, (encoder, revision) in ENCODERS.items():
        used = [corpus for corpus in corpora if models[corpus] == alias]
        if used:
            lines += [f"  {alias}:", f"    name: {encoder}", f"    revision: {revision}"]
            lines.append(f"    corpora: [{', '.join(used)}]")
    return lines


def baseline_models(corpora: tuple[str, ...] = tuple(CORPORA)) -> list[str]:
    names = [*CONVENTIONAL.values(), *RELATIONAL.values()]
    return [f"  {name}: {{baseline: {name}, corpora: [{', '.join(corpora)}]}}" for name in names]


def training_sections() -> list[str]:
    objectives = [f"  {name}: {{objective: {name}}}" for name in OBJECTIVES]
    return ["defaults:", f"  epochs: {EPOCHS}", "objectives:", *objectives, "grids:"]


def with_variants(lines: list[str], variants: dict[str, tuple[str, ...]]) -> list[str]:
    found = []
    for line in lines:
        corpus = line.strip().split(":")[0]
        if corpus in variants and line.startswith("  "):
            found += [line.replace(corpus, variant, 1) for variant in variants[corpus]]
        elif "corpora: [" in line:
            start, names = line.rstrip("}]").split("[")
            listed = [item for name in names.split(", ") for item in variants.get(name, (name,))]
            found.append(f"{start}[{', '.join(listed)}]" + "}" * line.endswith("}"))
        else:
            found.append(line)
    return found


def pair_closeness(models: dict, rates: dict, relation: dict) -> list[str]:
    lines = header(CLOSENESS, ALL_SEEDS, models, rates, False, HALVED) + training_sections()
    conditions = {"ce": ["individual", "random", "real"], "margin": ["random", "real"]}
    lines += transformer_grids(models, relation, conditions, "[1.0]", HALVED)
    return with_variants(lines, {name: tuple(f"{name}_{half}" for half in HALVES) for name in HALVED})


def matched_partner(models: dict, rates: dict, relation: dict, traditional: dict) -> list[str]:
    corpora = ("fakebr",)
    lines = header(MATCHED, ALL_SEEDS, models, rates, False, corpora)
    lines += [f"  {name}: {{baseline: {name}, corpora: [fakebr]}}" for name in RELATIONAL.values()]
    lines += training_sections() + transformer_grids(
        models, relation, dict.fromkeys(("ce", "margin"), ["matched"]), "[1.0]", corpora
    )
    for family, model in RELATIONAL.items():
        values = traditional["fakebr", family, family]
        lines += grid("fakebr", [model], [("matched", "pairwise")], values, "[1.0]")
    return lines


def shared_rates(document: dict) -> dict[tuple[str, str, str], dict]:
    return {(corpus, model, "ce"): values for (corpus, model, _), values in chosen(document).items()}


def portuguese_pairs() -> list[str]:
    corpora = tuple(PORTUGUESE_PAIRS)
    first = selection("p1_models")
    models, rates, relation = first["models"], shared_rates(first), chosen(selection("p1_relation"))
    lines = header(PORTUGUESE, ALL_SEEDS, models, rates, True, corpora) + baseline_models(corpora) + training_sections()
    both = [*UNPAIRED, *PAIRED]
    conditions = {"ce": [*both, "dissimilarity"], "margin": [*PAIRED], "contrastive": both}
    lines += transformer_grids(models, relation, conditions, "[1.0]", corpora)
    return lines + traditional_grids(chosen(selection("p1_traditional")), corpora, "[1.0]")


def supplementary(name: str, models: dict, rates: dict, relation: dict, traditional: dict) -> list[str]:
    seeds = NEW_SEEDS if name == "s3_more_seeds" else OFFICIAL_SEEDS
    if name == "s2_fakebr_neutralized":
        corpora = ("fakebr",)
        lines = header(name, seeds, models, rates, False, corpora) + baseline_models(corpora) + training_sections()
        conditions = {"ce": [*UNPAIRED, "random", "real"], "margin": ["real"]}
        lines += transformer_grids(models, relation, conditions, "[1.0]", corpora)
        lines += traditional_grids(traditional, corpora, "[1.0]")
        return with_variants(lines, {"fakebr": VARIANTS})
    lines = header(name, seeds, models, rates, external=True)
    if name == "s3_more_seeds":
        for corpus, sets in NEW_EXTERNAL.items():
            position = next(index for index, line in enumerate(lines) if line.startswith(f"  {corpus}: "))
            entry = {**CORPORA[corpus], "external": sets}
            rate = rates[corpus, models[corpus], "ce"]["learning_rate"]
            lines[position] = f"  {corpus}: {flow({**entry, 'learning_rate': f'{rate:.1e}'})}"
    lines += training_sections()
    if name == "s1_scarce_ranking":
        return lines + transformer_grids(models, relation, dict.fromkeys(RANKING, ["random", "real"]), REDUCED)
    if name == "s3_more_seeds":
        both, paired = [*UNPAIRED, *PAIRED], [*PAIRED]
        conditions = {"ce": both, "margin": paired, "logistic": paired, "contrastive": both}
        return lines + transformer_grids(models, relation, conditions, "[1.0]")
    conditions = {"ce": [*UNPAIRED, "real"], "margin": ["real"]}
    return lines + transformer_grids(models, relation, conditions, "[0.1, 0.25]", fixed_updates=True)


def build(kind: str) -> str:
    if kind == PORTUGUESE:
        return "\n".join(portuguese_pairs()) + "\n"
    e1, e2, e4 = selection("e1_models"), selection("e2_relation"), selection("e4_traditional")
    models, rates, relation = e1["models"], chosen(e1), chosen(e2)
    reduced_loss = e2["reduced_data_loss"]
    if kind in SUPPLEMENTARY:
        lines = supplementary(kind, models, rates, relation, chosen(e4))
    elif kind == CLOSENESS:
        lines = pair_closeness(models, rates, relation)
    elif kind == MATCHED:
        lines = matched_partner(models, rates, relation, chosen(e4))
    elif kind == "controls":
        lines = header("e3_controls", "[7, 11]", models, rates, external=False) + training_sections()
        lines += transformer_grids(models, relation, control_conditions(reduced_loss), "[1.0]")
    else:
        full, reduced = official_conditions(reduced_loss)
        lines = header("official", OFFICIAL_SEEDS, models, rates, external=True)
        lines += baseline_models() + training_sections()
        lines += transformer_grids(models, relation, full, "[1.0]")
        lines += transformer_grids(models, relation, reduced, REDUCED)
        lines += traditional_grids(chosen(e4))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a campaign from docs/selection and the matrix of the protocol")
    parser.add_argument("kind", choices=("controls", "official", *SUPPLEMENTARY, PORTUGUESE, CLOSENESS, MATCHED))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(build(options.kind))


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPORA: dict[str, dict] = {
    "puntuguese": {"max_length": 128},
    "fakebr": {"max_length": 512},
    "imdb_cad": {"max_length": 512, "external": "[imdb_contrast]"},
    "paradetox": {"max_length": 128},
}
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


def grid(corpus: str, models: list[str], conditions: list[tuple[str, str]], values: dict, fractions: str) -> list[str]:
    return [
        f"  - corpora: [{corpus}]",
        f"    models: [{', '.join(models)}]",
        f"    fractions: {fractions}",
        "    conditions:",
        *(f"      - {{strategy: {strategy}, loss: {loss}}}" for strategy, loss in conditions),
        "    overrides:",
        f"      selected: {flow(values)}",
    ]


def transformer_grids(models: dict, relation: dict, conditions: dict[str, list[str]], fractions: str) -> list[str]:
    lines = []
    for corpus in CORPORA:
        model = models[corpus]
        for loss in OBJECTIVES:
            if strategies := conditions.get(loss):
                values = relation[corpus, model, loss] if loss != "ce" else {}
                lines += grid(corpus, [model], [(name, loss) for name in strategies], values, fractions)
    return lines


def traditional_grids(settings: dict) -> list[str]:
    lines = []
    for corpus in CORPORA:
        for family, model in CONVENTIONAL.items():
            values = settings[corpus, family, family]
            lines += grid(corpus, [model], [("individual", "none")], values, ALL_FRACTIONS)
            if family in RELATIONAL:
                conditions = [(strategy, "pairwise") for strategy in PAIRED]
                lines += grid(corpus, [RELATIONAL[family]], conditions, values, ALL_FRACTIONS)
    return lines


def header(name: str, seeds: str, models: dict, rates: dict, external: bool) -> list[str]:
    lines = [f"name: {name}", f"seeds: {seeds}", "corpora:"]
    for corpus, settings in CORPORA.items():
        values = {key: value for key, value in settings.items() if external or key != "external"}
        rate = rates[corpus, models[corpus], "ce"]["learning_rate"]
        lines.append(f"  {corpus}: {flow({**values, 'learning_rate': f'{rate:.1e}'})}")
    lines.append("models:")
    for alias, (encoder, revision) in ENCODERS.items():
        used = [corpus for corpus in CORPORA if models[corpus] == alias]
        if used:
            corpora = f"    corpora: [{', '.join(used)}]"
            lines += [f"  {alias}:", f"    name: {encoder}", f"    revision: {revision}", corpora]
    return lines


def baseline_models() -> list[str]:
    corpora = ", ".join(CORPORA)
    names = [*CONVENTIONAL.values(), *RELATIONAL.values()]
    return [f"  {name}: {{baseline: {name}, corpora: [{corpora}]}}" for name in names]


def training_sections() -> list[str]:
    objectives = [f"  {name}: {{objective: {name}}}" for name in OBJECTIVES]
    return ["defaults:", "  epochs: 5", "objectives:", *objectives, "grids:"]


def build(kind: str) -> str:
    e1, e2, e4 = selection("e1_models"), selection("e2_relation"), selection("e4_traditional")
    models, rates, relation = e1["models"], chosen(e1), chosen(e2)
    reduced_loss = e2["reduced_data_loss"]
    if kind == "controls":
        lines = header("e3_controls", "[7, 11]", models, rates, external=False) + training_sections()
        lines += transformer_grids(models, relation, control_conditions(reduced_loss), "[1.0]")
    else:
        full, reduced = official_conditions(reduced_loss)
        lines = header("official", "[13, 21, 42, 73, 101]", models, rates, external=True)
        lines += baseline_models() + training_sections()
        lines += transformer_grids(models, relation, full, "[1.0]")
        lines += transformer_grids(models, relation, reduced, REDUCED)
        lines += traditional_grids(chosen(e4))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a campaign from docs/selection and the matrix of the protocol")
    parser.add_argument("kind", choices=("controls", "official"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.write_text(build(options.kind))


if __name__ == "__main__":
    main()

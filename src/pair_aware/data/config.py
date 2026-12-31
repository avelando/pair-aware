from pathlib import Path

import yaml

from pair_aware.paths import CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "corpora.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def known_corpora(config: dict) -> dict:
    variants = {
        name: {**config["corpora"][entry["variant_of"]], **entry}
        for name, entry in (config.get("variants") or {}).items()
    }
    external = config.get("external") or {}
    known = {**config["corpora"], **variants, **external}
    if len(known) < len(config["corpora"]) + len(variants) + len(external):
        raise ValueError("Corpora, variants and external sets need different names")
    return known


def corpus_names(config: dict) -> list[str]:
    return list(config["corpora"])


def selected_corpora(config: dict, choice: str) -> list[str]:
    names = corpus_names(config)
    if choice == "all":
        return names
    if choice not in names:
        raise ValueError(f"Unknown corpus: {choice}; expected one of {names} or all")
    return [choice]

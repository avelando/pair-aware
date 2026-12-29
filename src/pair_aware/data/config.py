from pathlib import Path

import yaml

from pair_aware.paths import CONFIG_DIR

CONFIG_PATH = CONFIG_DIR / "corpora.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def corpus_names(config: dict) -> list[str]:
    return list(config["corpora"])


def selected_corpora(config: dict, choice: str) -> list[str]:
    names = corpus_names(config)
    if choice == "all":
        return names
    if choice not in names:
        raise ValueError(f"Unknown corpus: {choice}; expected one of {names} or all")
    return [choice]

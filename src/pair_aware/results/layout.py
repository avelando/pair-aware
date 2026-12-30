import re
from pathlib import Path

CONDITION_FIELDS = ("corpus", "language", "model", "strategy", "loss", "configuration")
IDENTITY_FIELDS = (*CONDITION_FIELDS, "seed")
CONFIG_FILE = "config.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.csv"
HISTORY_FILE = "history.csv"
RUNTIME_FILE = "runtime.json"
COMPLETED_FILE = "completed.json"
RUN_DIRECTORY = re.compile(r"^seed_-?\d+$")
TEMPORARY_PREFIX = ".seed_"
FITTED = "fitted"
OFFICIAL, SUPPLEMENTARY = "official", "supplementary"
FROZEN_MODES = (OFFICIAL, SUPPLEMENTARY)


def check_identity(identity: dict) -> None:
    if set(identity) != set(IDENTITY_FIELDS):
        raise ValueError(f"Identity needs exactly the fields {IDENTITY_FIELDS}")
    for name in CONDITION_FIELDS:
        value = str(identity[name])
        if not value or value.startswith(".") or "/" in value or "\\" in value:
            raise ValueError(f"Invalid {name}: {value!r}")
    if isinstance(identity["seed"], bool) or int(identity["seed"]) != identity["seed"]:
        raise ValueError("seed must be an integer")


def relative_run_path(identity: dict) -> Path:
    check_identity(identity)
    return Path(*(str(identity[name]) for name in CONDITION_FIELDS), f"seed_{int(identity['seed'])}")

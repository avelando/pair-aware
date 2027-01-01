from typing import Any

from pair_aware.experiments.errors import ConfigError

TRAINING_FIELDS = {
    "max_length": int,
    "epochs": int,
    "learning_rate": float,
    "weight_decay": float,
    "warmup_ratio": float,
    "max_grad_norm": float,
    "texts_per_batch": int,
    "eval_texts_per_batch": int,
    "gradient_accumulation": int,
    "precision": str,
    "ce_weight": float,
    "relation_weight": float,
    "margin": float,
    "temperature": float,
    "updates": int,
    "contrast_set": str,
    "selection": str,
    "patience": int,
}
OBJECTIVE_FIELDS = {
    "objective": str,
    **{
        name: TRAINING_FIELDS[name]
        for name in ("ce_weight", "relation_weight", "margin", "temperature", "contrast_set")
    },
}
BASELINE_FIELDS = {
    "ngram_range": list,
    "stop_words": str,
    "min_df": int,
    "sublinear_tf": bool,
    "C": float,
    "lr_C": float,
    "svm_C": float,
    "lr_max_iter": int,
    "lowercase": bool,
    "rbf_max_iter": int,
    "svm_gamma": (str, float),
    "svm_max_iter": int,
    "rf_n_estimators": int,
    "rf_criterion": str,
    "rf_max_depth": int,
    "calibration_folds": int,
    "n_jobs": int,
}


def check_keys(value: object, where: str, required: tuple = (), optional: tuple = ()) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    missing = sorted(set(required) - set(value))
    unknown = sorted(str(key) for key in set(value) - set(required) - set(optional))
    if missing:
        raise ConfigError(f"{where} lacks keys: {missing}")
    if unknown:
        raise ConfigError(f"{where} has unknown keys: {unknown}")
    return value


def check_list(value: object, where: str, kind: type) -> list:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty list")
    return [convert(item, kind, where) for item in value]


def convert(value: object, kind: type | tuple, where: str) -> Any:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for candidate in kinds:
        if candidate is float and isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if type(value) is candidate:
            return value
    names = " or ".join(candidate.__name__ for candidate in kinds)
    raise ConfigError(f"{where} must be {names}, got {value!r}")


def typed(values: object, fields: dict, where: str) -> dict:
    values = check_keys(values, where, optional=tuple(fields))
    return {name: convert(value, fields[name], f"{where}.{name}") for name, value in values.items()}

MAX_THREADS = 8

DEFAULTS = {
    "ngram_range": (1, 2),
    "stop_words": "corpus",
    "lowercase": True,
    "min_df": 1,
    "sublinear_tf": False,
    "C": 1.0,
    "lr_C": None,
    "svm_C": None,
    "lr_max_iter": 1000,
    "svm_gamma": "scale",
    "rbf_max_iter": -1,
    "svm_max_iter": 10000,
    "rf_n_estimators": 100,
    "rf_criterion": "entropy",
    "rf_max_depth": 15,
    "calibration_folds": 5,
    "n_jobs": MAX_THREADS,
}


def resolve_parameters(params: dict | None) -> dict:
    params = dict(params or {})
    unknown = sorted(set(params) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown baseline parameters: {unknown}")
    resolved = {**DEFAULTS, **params}
    resolved["ngram_range"] = tuple(resolved["ngram_range"])
    resolved["lr_C"] = resolved["C"] if resolved["lr_C"] is None else resolved["lr_C"]
    resolved["svm_C"] = resolved["C"] if resolved["svm_C"] is None else resolved["svm_C"]
    resolved["n_jobs"] = max(1, min(resolved["n_jobs"], MAX_THREADS))
    return resolved

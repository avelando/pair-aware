from pathlib import Path

from pair_aware.experiments.hashing import value_sha256
from pair_aware.experiments.matrix import RunSpec
from pair_aware.results.layout import CONDITION_FIELDS

VERSION = 1
EXPLORATORY: dict = {"pair_artifacts": [], "ids_sha256": None}


def manifest_path(config_path: Path) -> Path:
    return config_path.with_suffix(".manifest.json")


def fingerprint(entry: dict, corpus: str, inputs: dict) -> str:
    corpora = inputs["corpora_sha256"]
    hashes = {name: corpora[name] for name in {entry["corpus"], corpus}}
    provenance = {
        key: inputs.get(key)
        for key in ("sources_sha256", "versions", "uv_lock_sha256", "containerfile_sha256", "encoder")
    }
    return value_sha256([entry, corpus, hashes, provenance])


def fit_entry(spec: RunSpec, record: dict) -> dict:
    return {
        "id": spec.fit_id,
        "corpus": spec.corpus,
        "model": spec.model,
        "revision": spec.settings.get("revision"),
        "baseline": spec.baseline,
        "strategy": spec.strategy,
        "loss": spec.loss,
        "nominal_fraction": spec.fraction,
        "seed": spec.seed,
        "settings": spec.resolved(),
        "settings_sha256": value_sha256(spec.resolved()),
        "deterministic": not spec.seed_dependent,
        **record,
    }


def manifest(specs: list[RunSpec], locked: dict, records: dict[str, dict], official: bool = True) -> dict:
    fits = []
    conditions = set()
    split = "test" if official else "validation"
    for spec in specs:
        entry = fit_entry(spec, records[spec.fit_id] if official else EXPLORATORY)
        internal = spec.identity()
        conditions.add(tuple(internal[name] for name in CONDITION_FIELDS))
        external = spec.external if official else ()
        entry["evaluations"] = [
            {
                "kind": "internal" if corpus == spec.corpus else "external",
                "identity": spec.identity(corpus, language),
                "fingerprint": fingerprint(entry, corpus, locked),
                "rows_sha256": locked["corpora_sha256"][corpus]["rows_sha256"][split],
            }
            for corpus, language in ((spec.corpus, spec.language), *external)
        ]
        fits.append(entry)
    return {
        "version": VERSION,
        "fits": fits,
        "totals": {
            "conditions": len(conditions),
            "fits": len(fits),
            "evaluations": sum(len(fit["evaluations"]) for fit in fits),
        },
    }


def pairs_by_fit(records: dict[str, dict]) -> list[dict]:
    unique: dict[str, dict] = {}
    for record in records.values():
        for item in record["pair_artifacts"]:
            unique[item["key"]] = item
    return [unique[key] for key in sorted(unique)]


def frozen_records(document: dict) -> dict[str, dict]:
    return {fit["id"]: {name: fit[name] for name in EXPLORATORY} for fit in document["fits"]}

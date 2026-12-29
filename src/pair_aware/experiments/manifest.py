from pathlib import Path

from pair_aware.experiments.hashing import value_sha256
from pair_aware.experiments.matrix import RunSpec
from pair_aware.results.layout import CONDITION_FIELDS

VERSION = 1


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


def fit_entry(spec: RunSpec, pairs: list[dict]) -> dict:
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
        "pair_artifacts": pairs,
    }


def manifest(specs: list[RunSpec], locked: dict, pairs: dict[str, list[dict]], official: bool = True) -> dict:
    fits = []
    conditions = set()
    for spec in specs:
        entry = fit_entry(spec, pairs.get(spec.fit_id, []))
        internal = spec.identity()
        conditions.add(tuple(internal[name] for name in CONDITION_FIELDS))
        external = spec.external if official else ()
        entry["evaluations"] = [
            {
                "kind": "internal" if corpus == spec.corpus else "external",
                "identity": spec.identity(corpus, language),
                "fingerprint": fingerprint(entry, corpus, locked),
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


def pairs_by_fit(records: dict[str, list[dict]]) -> list[dict]:
    unique: dict[str, dict] = {}
    for items in records.values():
        for item in items:
            unique[item["key"]] = item
    return [unique[key] for key in sorted(unique)]


def pairs_from_manifest(document: dict) -> dict[str, list[dict]]:
    return {fit["id"]: fit["pair_artifacts"] for fit in document["fits"]}

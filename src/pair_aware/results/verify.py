import argparse
import json
import math
from pathlib import Path

import pandas as pd

from pair_aware.evaluation import fit_threshold
from pair_aware.experiments.hashing import file_sha256, value_sha256
from pair_aware.experiments.store import COMPLETE, INCOMPATIBLE, INTERRUPTED, PENDING, inspect_run
from pair_aware.results.layout import CONDITION_FIELDS, CONFIG_FILE, FITTED, FROZEN_MODES, relative_run_path
from pair_aware.results.loader import Run, read_json, read_predictions, read_run, run_directories
from pair_aware.results.registry import verify_reference

TOLERANCE = 1e-9


def expected_evaluations(manifest: dict) -> tuple[dict[Path, tuple[dict, dict]], list[str]]:
    expected: dict[Path, tuple[dict, dict]] = {}
    errors = []
    if manifest["version"] != 1:
        errors.append("Unsupported manifest version")
    ids, conditions = set(), set()
    evaluations = 0
    for fit in manifest["fits"]:
        identity = fit["settings"]["identity"]
        conditions.add(tuple(identity[field] for field in CONDITION_FIELDS))
        if fit["id"] in ids:
            errors.append(f"Duplicate fit id in manifest: {fit['id']}")
        ids.add(fit["id"])
        if value_sha256(fit["settings"]) != fit["settings_sha256"] or value_sha256(identity) != fit["id"]:
            errors.append(f"Manifest fit identity or settings hash is invalid: {fit['id']}")
        if sum(item["kind"] == "internal" for item in fit["evaluations"]) != 1:
            errors.append(f"Fit needs one internal evaluation: {fit['id']}")
        for evaluation in fit["evaluations"]:
            path = relative_run_path(evaluation["identity"])
            evaluations += 1
            if path in expected:
                errors.append(f"Duplicate evaluation in manifest: {path}")
            expected[path] = (fit, evaluation)
    if manifest["totals"] != {"fits": len(manifest["fits"]), "evaluations": evaluations, "conditions": len(conditions)}:
        errors.append("Manifest totals do not match its entries")
    return expected, errors


def registry_ids(root: Path, run: Run, name: str) -> list[str]:
    path = verify_reference(root, "ids", run.config[f"{name}_ids"])
    ids = json.loads(path.read_bytes())
    if (
        not isinstance(ids, list)
        or not all(isinstance(item, str) and item for item in ids)
        or ids != sorted(set(ids))
        or len(ids) != run.config[f"{name}_examples"]
    ):
        raise ValueError(f"Invalid {name} ids registry")
    return ids


def verify_ids(run: Run, fit: dict, evaluation: dict, train: list[str], validation: list[str]) -> None:
    for name, expected in fit["ids_sha256"].items():
        if run.config[f"{name}_ids"]["sha256"] != expected:
            raise ValueError(f"The {name} ids differ from the manifest")
    evaluated = set(run.predictions["example_id"]) if evaluation["kind"] == "internal" else set()
    if set(train) & set(validation) or evaluated & {*train, *validation}:
        raise ValueError("Training, validation and test ids overlap")


def verify_pairs(root: Path, run: Run, fit: dict, train: list[str]) -> None:
    records = fit["pair_artifacts"]
    references = run.config["pair_tables"]
    if run.config["pair_artifacts"] != records or len(records) != len(references):
        raise ValueError("Pair artifact list differs from the manifest")
    if run.config["pairs_sha256"] != (records[0]["sha256"] if records else None):
        raise ValueError("Main pair hash differs from the manifest")
    for index, (record, reference) in enumerate(zip(records, references)):
        path = verify_reference(root, "pairs", reference)
        if reference["sha256"] != record["sha256"]:
            raise ValueError("Pair hash differs from the manifest")
        table = pd.read_csv(path, dtype={"positive_id": str, "negative_id": str}, keep_default_na=False)
        dynamic = fit["strategy"] == "random_dynamic"
        columns = ["positive_id", "negative_id"] + (["epoch"] if dynamic else [])
        if list(table.columns) != columns or table.empty:
            raise ValueError("Invalid pair registry columns or empty pair table")
        if dynamic:
            epochs = fit["settings"]["settings"].get("epochs", 1)
            if sorted(table["epoch"].unique()) != list(range(1, epochs + 1)):
                raise ValueError("Dynamic pair epochs differ from planned epochs")
        batches = [rows for _, rows in table.groupby("epoch", sort=False)] if dynamic else [table]
        for rows in batches:
            ids = rows["positive_id"].tolist() + rows["negative_id"].tolist()
            if len(ids) != len(set(ids)) or set(ids) - set(train) or (index == 0 and sorted(ids) != train):
                raise ValueError("Pair table does not use the expected training ids")


def verify_threshold(run: Run, validation_ids: list[str], validation_root: Path | None) -> None:
    if validation_root is None:
        return
    path = validation_root / f"{run.config['fit_id']}.csv"
    if not path.is_file():
        raise ValueError("Validation predictions are missing, so the fitted threshold cannot be recomputed")
    if file_sha256(path) != run.config["validation_predictions_sha256"]:
        raise ValueError("Validation predictions hash does not match")
    predictions = read_predictions(path)
    if sorted(predictions["example_id"]) != validation_ids:
        raise ValueError("Validation prediction ids differ from the registry")
    threshold = fit_threshold(predictions)
    if not math.isclose(threshold, run.metrics[FITTED]["threshold"], rel_tol=TOLERANCE, abs_tol=TOLERANCE):
        raise ValueError("Fitted threshold differs from the recomputed validation threshold")


def check_consistency(run: Run, fit: dict, train: list[str], seen: dict[tuple, object]) -> None:
    identity, config = run.identity, run.config
    checks = {
        ("test ids or labels", identity["corpus"]): config["evaluation_ids_sha256"],
        ("training ids", fit["corpus"], fit["nominal_fraction"], fit["seed"]): train,
        ("validation ids", fit["corpus"]): config["validation_ids"]["sha256"],
        ("threshold or validation predictions", fit["id"]): (
            run.metrics[FITTED]["threshold"],
            config["validation_predictions_sha256"],
        ),
    }
    checks.update({("pair hash", pair["key"]): pair["sha256"] for pair in fit["pair_artifacts"]})
    for key, observed in checks.items():
        if seen.setdefault(key, observed) != observed:
            raise ValueError(f"{key[0]} differ for {key[1:]}")


def compatible(run: Run, fit: dict, evaluation: dict) -> bool:
    config = run.config
    return (
        config.get("mode") in FROZEN_MODES
        and config.get("fit_id") == fit["id"]
        and config.get("settings_sha256") == fit["settings_sha256"]
        and config.get("deterministic") is fit["deterministic"]
        and config.get("nominal_fraction") == fit["nominal_fraction"]
        and config.get("trained_on") == (fit["corpus"] if evaluation["kind"] == "external" else None)
        and config.get("evaluation_split") == "test"
        and all(config.get(key) == value for key, value in fit["settings"].items())
    )


def verify_runs(root: Path, manifest: dict, validation_root: Path | None = None) -> dict:
    expected, problems = expected_evaluations(manifest)
    missing, incomplete, corrupted, incompatible, unexpected, duplicate = [], [], [], [], [], []
    seen: dict[tuple, object] = {}
    declared: set[Path] = set()
    staging = set()
    count = 0
    for directory in run_directories(root):
        relative = directory.relative_to(root)
        if directory.name.startswith(".seed_"):
            seed_directory = directory.name[1:].split(".", 1)[0]
            staging.add(relative.with_name(seed_directory))
            continue
        try:
            claimed = relative_run_path(read_json(directory / CONFIG_FILE)["identity"])
        except (OSError, ValueError, KeyError, TypeError):
            claimed = relative
        if claimed in declared:
            duplicate.append(str(claimed))
        declared.add(claimed)
        if relative not in expected:
            unexpected.append(str(relative))
    for relative, (fit, evaluation) in expected.items():
        status, reason = inspect_run(root, evaluation["identity"], evaluation["fingerprint"], evaluation["rows_sha256"])
        if status == PENDING:
            missing.append(str(relative))
        elif status == INTERRUPTED:
            incomplete.append(str(relative))
        elif status == INCOMPATIBLE:
            incompatible.append(f"{relative}: {reason}")
        elif status != COMPLETE:
            corrupted.append(f"{relative}: {reason}")
        else:
            try:
                run = read_run(root, root / relative)
                if not compatible(run, fit, evaluation):
                    incompatible.append(f"{relative}: configuration differs from the manifest")
                    continue
                train = registry_ids(root, run, "train")
                validation = registry_ids(root, run, "validation")
                verify_ids(run, fit, evaluation, train, validation)
                verify_pairs(root, run, fit, train)
                verify_threshold(run, validation, validation_root)
                check_consistency(run, fit, train, seen)
                count += 1
            except (OSError, ValueError, TypeError, KeyError) as error:
                corrupted.append(f"{relative}: {error}")
    unexpected.extend(str(path) for path in sorted(staging - expected.keys()))
    return {
        "n_runs": count,
        "thresholds_recomputed": validation_root is not None,
        "problems": problems,
        "missing": missing,
        "incomplete": incomplete,
        "corrupted": corrupted,
        "incompatible": incompatible,
        "unexpected": unexpected,
        "duplicate": duplicate,
        "ok": bool(count) and not any((problems, missing, incomplete, corrupted, incompatible, unexpected, duplicate)),
    }


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.results.verify")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--skip-thresholds", action="store_true", help="Accept absent validation predictions")
    options = parser.parse_args(arguments)
    base = options.manifest.resolve().parent.parent
    root = options.root.resolve()
    if root.name == "runs" and "results" in (parents := [parent.name for parent in root.parents]):
        base = root.parents[parents.index("results") + 1]
    validation_root = options.validation_root or base / "artifacts/validation_predictions"
    try:
        report = verify_runs(
            options.root, read_json(options.manifest), None if options.skip_thresholds else validation_root
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {"ok": False, "problems": [f"Invalid manifest: {error}"]}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

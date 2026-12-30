import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pair_aware.evaluation import evaluate, fit_threshold
from pair_aware.experiments.hashing import file_sha256, value_sha256
from pair_aware.experiments.store import run_state
from pair_aware.results import load_runs, run_directory, write_run
from pair_aware.results.integrity import THRESHOLD_PROCEDURE, metrics_for
from pair_aware.results.layout import COMPLETED_FILE, CONDITION_FIELDS
from pair_aware.results.registry import ids_sha256, register, register_ids
from pair_aware.results.summarize import comparison_rows, summarize
from pair_aware.results.verify import verify_runs
from pair_aware.results.writer import checksums, prediction_bytes
from pair_aware.schema import rows_signature


def identity(seed=13, model="bert", strategy="real", corpus="puns"):
    return {
        "corpus": corpus,
        "language": "pt",
        "model": model,
        "strategy": strategy,
        "loss": "margin",
        "configuration": "base",
        "seed": seed,
    }


def predictions(positive=1.0):
    scores = [positive, -1.0, 2.0, -2.0]
    return pd.DataFrame(
        {
            "example_id": ["001", "002", "003", "004"],
            "pair_id": ["a", "a", "b", "b"],
            "label": [1, 0, 1, 0],
            "score": scores,
            "probability": 1 / (1 + np.exp(-np.array(scores))),
        }
    )


def save(root, run, positive=1.0, deterministic=False, **changes):
    frame = predictions(positive)
    return write_run(
        root,
        run,
        {"deterministic": deterministic, "nominal_fraction": 1.0, **changes},
        metrics_for(frame, 0.5, {}),
        frame,
        [{"epoch": 1, "loss": 0.5}],
        {"total_seconds": 1.0},
    )


def seal(path):
    (path / COMPLETED_FILE).write_text(json.dumps({"version": 1, "files": checksums(path)}))


def official(root, run, *, validation_root=None, frame=None, train_ids=None, artifact_key=""):
    frame = predictions() if frame is None else frame
    validation = predictions(0.8).assign(example_id=["v1", "v2", "v3", "v4"])
    train = pd.DataFrame({"example_id": ["t1", "t2"] if train_ids is None else train_ids})
    threshold = fit_threshold(validation)
    fit_id = value_sha256(run)
    refs = []
    records = []
    if artifact_key:
        pairs = f"positive_id,negative_id\n{train.iloc[0, 0]},{train.iloc[1, 0]}\n"
        refs = [register(root, "pairs", pairs.encode())]
        records = [{"key": artifact_key, "sha256": refs[0]["sha256"]}]
    settings = {"identity": run, "settings": {"epochs": 1}, "baseline": None}
    fingerprint = value_sha256([settings, fit_id])
    fit = {
        "id": fit_id,
        "corpus": run["corpus"],
        "strategy": run["strategy"],
        "seed": run["seed"],
        "nominal_fraction": 1.0,
        "settings": settings,
        "settings_sha256": value_sha256(settings),
        "deterministic": False,
        "pair_artifacts": records,
        "ids_sha256": {"train": ids_sha256(train), "validation": ids_sha256(validation)},
        "evaluations": [
            {
                "kind": "internal",
                "identity": run,
                "fingerprint": fingerprint,
                "rows_sha256": rows_signature(predictions()),
            }
        ],
    }
    directory = write_run(
        root,
        run,
        {
            **settings,
            "mode": "official",
            "evaluation_split": "test",
            "nominal_fraction": 1.0,
            "deterministic": False,
            "fit_id": fit_id,
            "settings_sha256": fit["settings_sha256"],
            "fingerprint": fingerprint,
            "validation_predictions_sha256": None,
            "train_ids": register_ids(root, train),
            "train_examples": len(train),
            "validation_ids": register_ids(root, validation),
            "validation_examples": len(validation),
            "evaluation_ids_sha256": rows_signature(frame),
            "pair_tables": refs,
            "pair_artifacts": records,
            "pairs_sha256": records[0]["sha256"] if records else None,
            "threshold": {"procedure": THRESHOLD_PROCEDURE, "value": threshold},
        },
        metrics_for(frame, threshold, {}),
        frame,
        None,
        {"total_seconds": 1},
    )
    if validation_root is not None:
        validation_root.mkdir(exist_ok=True)
        path = validation_root / f"{fit_id}.csv"
        path.write_bytes(prediction_bytes(validation))
        config = json.loads((directory / "config.json").read_text())
        config["config"]["validation_predictions_sha256"] = file_sha256(path)
        (directory / "config.json").write_text(json.dumps(config))
        seal(directory)
    return directory, fit


def manifest(*fits):
    conditions = {tuple(fit["settings"]["identity"][field] for field in CONDITION_FIELDS) for fit in fits}
    return {
        "version": 1,
        "fits": list(fits),
        "totals": {
            "fits": len(fits),
            "conditions": len(conditions),
            "evaluations": sum(len(fit["evaluations"]) for fit in fits),
        },
    }


def test_write_and_load(tmp_path):
    path = save(tmp_path, identity())
    assert path == run_directory(tmp_path, identity())
    assert path == tmp_path / "puns/pt/bert/real/margin/base/seed_13"
    assert sorted(item.name for item in path.iterdir()) == [
        COMPLETED_FILE,
        "config.json",
        "history.csv",
        "metrics.json",
        "predictions.csv",
        "runtime.json",
    ]
    marker = json.loads((path / COMPLETED_FILE).read_text())
    for name, data in marker["files"].items():
        assert data == {"sha256": file_sha256(path / name), "size": (path / name).stat().st_size}
    runs, incomplete = load_runs(tmp_path)
    assert not incomplete
    assert runs[0].identity == identity()
    assert runs[0].predictions["example_id"].tolist() == ["001", "002", "003", "004"]
    with pytest.raises(FileExistsError):
        save(tmp_path, identity())


def test_text_is_rejected(tmp_path):
    frame = predictions()
    for bad_frame, config, history in (
        (frame.assign(text="secret"), {}, None),
        (frame, {"text": "secret"}, None),
        (frame, {}, [{"text": "secret"}]),
    ):
        with pytest.raises(ValueError):
            write_run(tmp_path, identity(), config, evaluate(frame), bad_frame, history, {})
    assert not list(tmp_path.rglob("*.csv"))


def test_failed_write_leaves_nothing(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError):
        save(tmp_path, identity())
    assert not [path for path in tmp_path.rglob("*") if path.is_file() or "seed_" in path.name]


def test_integrity_classifies_pending_interrupted_corrupted_and_incompatible(tmp_path):
    run = identity()
    assert run_state(tmp_path, run) == "pending"
    path = save(tmp_path, run, fingerprint="sha", evaluation_ids_sha256=rows_signature(predictions()))
    assert run_state(tmp_path, run, "sha", rows_signature(predictions())) == "complete"
    assert run_state(tmp_path, run, "sha", "other set") == "corrupted"
    assert run_state(tmp_path, run, "other fingerprint") == "incompatible"
    marker = path / COMPLETED_FILE
    content = marker.read_bytes()
    marker.unlink()
    assert run_state(tmp_path, run) == "interrupted"
    marker.write_bytes(content)
    (path / "metrics.json").write_text("{")
    assert run_state(tmp_path, run) == "corrupted"
    with pytest.raises(FileExistsError):
        save(tmp_path, run)
    assert load_runs(tmp_path) == ([], [path])


@pytest.mark.parametrize("column,value", [("score", np.inf), ("example_id", "999"), ("label", 0)])
def test_run_checks_finite_scores_and_identities_even_if_resealed(tmp_path, column, value):
    run = identity()
    path = save(tmp_path, run, evaluation_ids_sha256=rows_signature(predictions()))
    table = predictions()
    table.loc[0, column] = value
    table.to_csv(path / "predictions.csv", index=False)
    seal(path)
    assert run_state(tmp_path, run) == "corrupted"


def test_aggregation(tmp_path):
    root, output = tmp_path / "runs", tmp_path / "summary"
    save(root, identity(13), positive=1.0)
    save(root, identity(21), positive=-3.0)
    save(root, identity(13, "logreg", "individual"), deterministic=True, baseline="tfidf_logreg")
    save(root, identity(13, "pairwise", "random"), positive=1.0, baseline="pairwise_logreg")
    save(root, identity(21, "pairwise", "random"), positive=-3.0, baseline="pairwise_logreg")
    assert summarize(root, output)["n_runs"] == 5
    summary = pd.read_csv(output / "summary.csv", keep_default_na=False).set_index("model")
    values = [evaluate(predictions(value))["accuracy"] for value in (1.0, -3.0)]
    assert float(str(summary.loc["bert", "accuracy_mean"])) == pytest.approx(np.mean(values))
    assert float(str(summary.loc["bert", "accuracy_std"])) == pytest.approx(np.std(values, ddof=1))
    assert summary.loc["bert", "n"] == 2
    assert bool(summary.loc["logreg", "deterministic"])
    assert summary.loc["logreg", "accuracy_std"] == "n/a"
    assert not summary.loc["pairwise", "deterministic"]
    assert float(str(summary.loc["pairwise", "accuracy_std"])) > 0
    mean = pd.read_csv(output / "confusion_mean.csv")
    row = mean[(mean["model"] == "bert") & (mean["threshold_rule"] == "zero")].iloc[0]
    assert (row["n"], row["tp"], row["fn"], row["tn"]) == (2, 1.5, 0.5, 2.0)
    assert len(pd.read_csv(output / "confusion_per_run.csv")) == 10
    assert "n/a" in (output / "comparison_linear_puns_pt.md").read_text()
    assert (output / "comparison_linear_puns_pt_fitted.csv").exists()
    assert all("score_margin_" not in name for name in summary.columns)
    assert set(pd.read_csv(output / "native_score_margins.csv")["model_family"]) == {"logreg", "transformer"}


def test_summary_counts_collapsed_runs_and_keeps_them_in_the_means(tmp_path):
    root, output = tmp_path / "runs", tmp_path / "summary"
    save(root, identity(13))
    save(root, identity(13, strategy="random"))
    collapsed = predictions().assign(score=[1.0, 2.0, 3.0, 4.0])
    collapsed["probability"] = 1 / (1 + np.exp(-collapsed["score"]))
    write_run(
        root,
        identity(21),
        {"deterministic": False, "nominal_fraction": 1.0},
        metrics_for(collapsed, 0.5, {}),
        collapsed,
        [{"epoch": 1, "loss": 0.7}],
        {"total_seconds": 1.0},
    )
    summarize(root, output)
    summary = pd.read_csv(output / "summary.csv").set_index("strategy")
    assert summary["single_class_runs"].to_dict() == {"real": 1, "random": 0}
    assert summary.loc["real", "n"] == 2
    assert summary.loc["real", "accuracy_mean"] == pytest.approx(0.75)
    assert "single_class_runs" in (output / "comparison_strategy_puns_pt.md").read_text()


def test_verification_detects_missing_duplicated_and_unexpected(tmp_path):
    first, fit = official(tmp_path, identity(13))
    other_root = tmp_path / "outside"
    _, missing = official(other_root, identity(42))
    shutil.rmtree(other_root)
    report = verify_runs(tmp_path, manifest(fit, missing))
    assert not report["ok"] and report["missing"] == ["puns/pt/bert/real/margin/base/seed_42"]
    assert verify_runs(tmp_path, manifest(fit))["ok"]
    duplicate = run_directory(tmp_path, identity(21))
    shutil.copytree(first, duplicate)
    report = verify_runs(tmp_path, manifest(fit, fit))
    assert not report["ok"]
    assert report["unexpected"] == ["puns/pt/bert/real/margin/base/seed_21"]
    assert report["duplicate"] == ["puns/pt/bert/real/margin/base/seed_13"]
    assert any("Duplicate fit" in problem for problem in report["problems"])


def test_verification_recomputes_metrics_at_both_thresholds(tmp_path):
    path, fit = official(tmp_path, identity())
    metrics = json.loads((path / "metrics.json").read_text())
    metrics["f1_macro"] = 0.123
    metrics["fitted"]["accuracy"] = 0.456
    (path / "metrics.json").write_text(json.dumps(metrics))
    seal(path)
    errors = verify_runs(tmp_path, manifest(fit))["corrupted"]
    assert len(errors) == 1
    assert "f1_macro differs" in errors[0] and "fitted.accuracy differs" in errors[0]


def test_verification_recomputes_threshold_when_validation_predictions_exist(tmp_path):
    root, validation = tmp_path / "runs", tmp_path / "validation"
    path, fit = official(root, identity(), validation_root=validation)
    assert verify_runs(root, manifest(fit), validation)["ok"]
    config = json.loads((path / "config.json").read_text())
    config["config"]["threshold"]["value"] = 9.0
    (path / "config.json").write_text(json.dumps(config))
    (path / "metrics.json").write_text(json.dumps(metrics_for(predictions(), 9.0, {})))
    seal(path)
    assert "recomputed validation threshold" in verify_runs(root, manifest(fit), validation)["corrupted"][0]


def test_verification_detects_different_test_sets_and_training_ids(tmp_path):
    _, fit1 = official(tmp_path, identity(model="base"))
    frame = predictions().assign(example_id=["101", "102", "103", "104"])
    _, fit2 = official(tmp_path, identity(model="wrongtest"), frame=frame)
    _, fit3 = official(tmp_path, identity(model="wrongtrain"), train_ids=["x1", "x2"])
    errors = verify_runs(tmp_path, manifest(fit1, fit2, fit3))["corrupted"]
    assert any("wrongtest" in problem and "expected evaluation set" in problem for problem in errors)
    assert any("training ids differ" in problem for problem in errors)


def test_verification_detects_different_artifact_hash_for_shared_pair_key(tmp_path):
    _, fit1 = official(tmp_path, identity(13), artifact_key="shared")
    _, fit2 = official(tmp_path, identity(21), artifact_key="shared", train_ids=["n1", "n2"])
    report = verify_runs(tmp_path, manifest(fit1, fit2))
    assert any("pair hash differ" in problem for problem in report["corrupted"])


def test_verification_rejects_validation_results_presented_as_test(tmp_path):
    frame = predictions(0.8).assign(example_id=["v1", "v2", "v3", "v4"])
    _, fit = official(tmp_path, identity(), frame=frame)
    assert "expected evaluation set" in verify_runs(tmp_path, manifest(fit))["corrupted"][0]
    fit["evaluations"][0]["rows_sha256"] = rows_signature(frame)
    assert "ids overlap" in verify_runs(tmp_path, manifest(fit))["corrupted"][0]


@pytest.mark.parametrize("name", ["train", "validation"])
def test_verification_binds_training_and_validation_ids_to_the_manifest(tmp_path, name):
    _, fit = official(tmp_path, identity())
    fit["ids_sha256"][name] = "0" * 64
    assert f"The {name} ids differ" in verify_runs(tmp_path, manifest(fit))["corrupted"][0]


def test_verification_requires_validation_predictions_unless_skipped(tmp_path):
    root, validation = tmp_path / "runs", tmp_path / "validation"
    _, fit = official(root, identity(), validation_root=validation)
    next(validation.glob("*.csv")).unlink()
    assert "Validation predictions are missing" in verify_runs(root, manifest(fit), validation)["corrupted"][0]
    report = verify_runs(root, manifest(fit))
    assert report["ok"] and not report["thresholds_recomputed"]


def test_registry_never_overwrites_a_corrupted_reused_file(tmp_path):
    ref = register(tmp_path, "pairs", b"positive_id,negative_id\np,n\n")
    path = tmp_path / ref["path"]
    mtime = path.stat().st_mtime_ns
    assert register(tmp_path, "pairs", path.read_bytes()) == ref and path.stat().st_mtime_ns == mtime
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupted"):
        register(tmp_path, "pairs", b"positive_id,negative_id\np,n\n")
    assert path.read_bytes() == b"broken"


def test_command_line(tmp_path):
    _, fit = official(tmp_path / "runs", identity())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest(fit)))
    for arguments in (
        ["pair_aware.results.summarize", "--root", "runs", "--output", "summary"],
        ["pair_aware.results.verify", "--root", "runs", "--manifest", "manifest.json", "--skip-thresholds"],
    ):
        completed = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-m", *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr


def test_comparisons_vary_one_factor_within_matched_conditions():
    fields = ["model", "strategy", "loss", "configuration", "nominal_fraction", "baseline"]
    frame = pd.DataFrame(
        [
            ("bert", "real", "ce", "full", 1.0, None),
            ("bert", "random", "ce", "full", 1.0, None),
            ("bert", "real", "margin", "full", 1.0, None),
            ("bert", "real", "ce", "fraction_050", 0.5, None),
            ("bert", "real", "ce", "fraction_025-unmatched", 0.25, None),
            ("lr", "individual", "none", "full", 1.0, "tfidf_logreg"),
            ("paired", "real", "pairwise", "full", 1.0, "pairwise_logreg"),
            ("svm", "individual", "none", "full", 1.0, "tfidf_linear_svm"),
        ],
        columns=fields,
    )
    assert set(comparison_rows(frame, "strategy").index) == {0, 1}
    assert set(comparison_rows(frame, "loss").index) == {0, 2}
    assert set(comparison_rows(frame, "fraction").index) == {0, 3}
    assert set(comparison_rows(frame, "linear").index) == {5, 6}

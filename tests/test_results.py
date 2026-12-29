import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pair_aware.evaluation import evaluate
from pair_aware.results import load_runs, run_directory, write_run
from pair_aware.results.summarize import summarize
from pair_aware.results.verify import verify_runs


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


def predictions(positive):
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


def save(root, run, positive=1.0, seed_dependent=True, **changes):
    frame = predictions(positive)
    metrics = {**evaluate(frame), "fitted": {"threshold": 0.5, **evaluate(frame, 0.5)}}
    return write_run(
        root,
        run,
        {"seed_dependent": seed_dependent, **changes},
        metrics,
        frame,
        [{"epoch": 1, "loss": 0.5}],
        {"seconds": 1.0},
    )


def test_write_and_load(tmp_path):
    path = save(tmp_path, identity())
    assert path == run_directory(tmp_path, identity())
    assert path == tmp_path / "puns/pt/bert/real/margin/base/seed_13"
    assert sorted(item.name for item in path.iterdir()) == [
        "completed",
        "config.json",
        "history.csv",
        "metrics.json",
        "predictions.csv",
        "runtime.json",
    ]
    runs, incomplete = load_runs(tmp_path)
    assert not incomplete
    assert runs[0].identity == identity()
    assert runs[0].predictions["example_id"].tolist() == ["001", "002", "003", "004"]
    with pytest.raises(FileExistsError):
        save(tmp_path, identity())


def test_text_is_rejected(tmp_path):
    frame = predictions(1.0)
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


def test_incomplete_runs_are_ignored(tmp_path):
    save(tmp_path, identity(13))
    (save(tmp_path, identity(21)) / "completed").unlink()
    (save(tmp_path, identity(42)) / "metrics.json").write_text("{")
    runs, incomplete = load_runs(tmp_path)
    assert [run.identity["seed"] for run in runs] == [13]
    assert sorted(path.name for path in incomplete) == ["seed_21", "seed_42"]
    save(tmp_path, identity(21))
    assert len(load_runs(tmp_path)[0]) == 2


def test_aggregation(tmp_path):
    root, output = tmp_path / "runs", tmp_path / "summary"
    save(root, identity(13), positive=1.0)
    save(root, identity(21), positive=-3.0)
    for seed in (13, 21):
        save(root, identity(seed, "logreg", "individual"), seed_dependent=False)
    save(root, identity(13, "pairwise", "random"), positive=1.0, seed_dependent=False)
    save(root, identity(21, "pairwise", "random"), positive=-3.0, seed_dependent=False)
    assert summarize(root, output)["n_runs"] == 6
    summary = pd.read_csv(output / "summary.csv", keep_default_na=False).set_index("model")
    values = [evaluate(predictions(value))["accuracy"] for value in (1.0, -3.0)]
    assert float(summary.loc["bert", "accuracy_mean"]) == pytest.approx(np.mean(values))
    assert float(summary.loc["bert", "accuracy_std"]) == pytest.approx(np.std(values, ddof=1))
    assert summary.loc["bert", "n"] == 2
    assert bool(summary.loc["logreg", "deterministic"])
    assert summary.loc["logreg", "accuracy_std"] == "n/a"
    assert not summary.loc["pairwise", "deterministic"]
    assert float(summary.loc["pairwise", "accuracy_std"]) > 0
    mean = pd.read_csv(output / "confusion_mean.csv")
    row = mean[(mean["model"] == "bert") & (mean["threshold_rule"] == "zero")].iloc[0]
    assert (row["n"], row["tp"], row["fn"], row["tn"]) == (2, 1.5, 0.5, 2.0)
    assert len(pd.read_csv(output / "confusion_per_run.csv")) == 12
    assert "n/a" in (output / "comparison_puns_pt.md").read_text()
    assert (output / "comparison_puns_pt_fitted.csv").exists()


def test_verification(tmp_path):
    save(tmp_path, identity(13))
    path = save(tmp_path, identity(21))
    report = verify_runs(tmp_path, [identity(13), identity(42)])
    assert report["missing"] == ["puns/pt/bert/real/margin/base/seed_42"]
    assert not report["problems"]
    assert verify_runs(tmp_path)["ok"]
    metrics = json.loads((path / "metrics.json").read_text())
    metrics["f1_macro"] = 0.123
    metrics["fitted"]["accuracy"] = 0.456
    (path / "metrics.json").write_text(json.dumps(metrics))
    problems = verify_runs(tmp_path)["problems"]
    assert len(problems) == 2
    assert "f1_macro" in problems[0]


def test_verification_detects_different_test_sets(tmp_path):
    save(tmp_path, identity(13))
    path = save(tmp_path, identity(21))
    frame = pd.read_csv(path / "predictions.csv", dtype=str)
    frame["example_id"] = frame["example_id"] + "x"
    frame.to_csv(path / "predictions.csv", index=False)
    assert any("differ" in problem for problem in verify_runs(tmp_path)["problems"])


def test_command_line(tmp_path):
    save(tmp_path / "runs", identity())
    for arguments in (
        ["pair_aware.results.summarize", "--root", "runs", "--output", "summary"],
        ["pair_aware.results.verify", "--root", "runs"],
    ):
        completed = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-m", *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr

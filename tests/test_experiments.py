import copy
import fcntl
import json
import os
import signal
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import BertConfig, BertModel, BertTokenizer

from pair_aware import schema
from pair_aware.experiments import access, execute, freeze, gpu, inputs, plan, prepare_similarity, run
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import ConfigError, GpuError, PreflightError
from pair_aware.experiments.matrix import expand
from pair_aware.experiments.project import Project
from pair_aware.experiments.signals import Interrupted, SignalGuard
from pair_aware.models import Classifier
from pair_aware.pairing import embeddings
from pair_aware.paths import CONFIG_DIR
from pair_aware.results import load_runs
from pair_aware.results.verify import verify_runs
from pair_aware.training import loop

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "xx", "yy", "zz", "secret"]
SPLIT_PAIRS = {"train": 12, "validation": 6, "test": 6}
CAMPAIGN = {
    "name": "toy",
    "seeds": [13, 21],
    "corpora": {"toy": {"max_length": 12, "external": ["toy_contrast"]}},
    "models": {
        "logreg": {"baseline": "tfidf_logreg", "corpora": ["toy"]},
        "pairlog": {"baseline": "pairwise_logreg", "corpora": ["toy"]},
        "tiny": {"name": "tiny", "revision": "main", "corpora": ["toy"]},
    },
    "defaults": {"epochs": 1, "learning_rate": 1e-2, "precision": "fp32"},
    "objectives": {"ce": {"objective": "ce"}, "margin": {"objective": "margin"}},
    "grids": [
        {"corpora": ["toy"], "models": ["logreg"], "conditions": [{"strategy": "individual", "loss": "none"}]},
        {"corpora": ["toy"], "models": ["pairlog"], "conditions": [{"strategy": "real", "loss": "pairwise"}]},
        {"corpora": ["toy"], "models": ["tiny"], "conditions": [{"strategy": "real", "loss": "margin"}]},
    ],
}


def tiny_classifier(name, revision):
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    return Classifier(BertModel(config, add_pooling_layer=False))


@pytest.fixture(autouse=True)
def tiny_environment(monkeypatch):
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    monkeypatch.setattr(loop, "load_classifier", tiny_classifier)
    monkeypatch.setattr(loop, "load_tokenizer", lambda name, revision: BertTokenizer(vocab=vocabulary))
    monkeypatch.setattr(gpu.GpuGuard, "check", lambda self: None)


def corpus_rows(corpus, splits):
    rows = []
    for split, count in splits.items():
        for pair in range(count):
            filler = " ".join(["xx", "yy", "zz"][: 1 + pair % 3])
            marker = " secret" if split == "test" else ""
            for label, word in ((1, "Good"), (0, "Bad")):
                rows.append(
                    {
                        "example_id": f"{corpus}:{split}{pair:02d}{label}",
                        "corpus": corpus,
                        "language": "pt",
                        "variety": "",
                        "pair_id": f"{corpus}:{split}{pair:02d}",
                        "group_id": f"{corpus}:g{split}{pair:02d}",
                        "pair_type": "counterfactual",
                        "text": f"{word} {filler}{marker}",
                        "label": label,
                        "label_name": word.lower(),
                        "split": split,
                    }
                )
    return rows


def write_corpus(project, corpus, splits):
    path = project.processed_dir / corpus / "examples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in corpus_rows(corpus, splits)))


def git(project, *arguments):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(project.root), *identity, *arguments], check=True, capture_output=True)


def commit(project, message="change"):
    git(project, "add", "-A")
    git(project, "commit", "-m", message)


def write_campaign(project, document=CAMPAIGN):
    path = project.root / "configs" / "official.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    project = Project(
        root,
        root / "data" / "processed",
        root / "configs" / "corpora.yaml",
        root / "artifacts",
        root / "results" / "official",
    )
    project.source_dir.mkdir(parents=True)
    project.corpora_config.parent.mkdir(parents=True)
    (project.source_dir / "module.py").write_text("VALUE = 1\n")
    project.uv_lock.write_text("lock\n")
    (root / ".gitignore").write_text("/data/\n/artifacts/\n")
    corpora = {"toy": {"language": "pt"}, "toy_contrast": {"language": "pt", "evaluation_for": "toy"}}
    project.corpora_config.write_text(yaml.safe_dump({"corpora": corpora}))
    write_corpus(project, "toy", SPLIT_PAIRS)
    write_corpus(project, "toy_contrast", {"test": 4})
    write_campaign(project)
    git(project, "init", "-q")
    commit(project)
    return project


def config_of(project):
    return str(project.root / "configs" / "official.yaml")


def launch(project, mode="exploratory", *extra):
    return run.main(["--config", config_of(project), "--mode", mode, *extra], project)


def frozen(project):
    assert freeze.main(["--config", config_of(project)], project) == 0
    commit(project, "freeze")
    return project


def exploratory_root(project):
    return project.artifacts_dir / "exploratory" / "toy"


def official_root(project):
    return project.official_dir / "runs"


def specs_for(project, document):
    return expand(load_campaign(write_campaign(project, document), project.corpora_config))


def changed(**sections):
    document = copy.deepcopy(CAMPAIGN)
    document.update(sections)
    return document


def grid(model, strategy, loss, **extra):
    condition = {"strategy": strategy, "loss": loss}
    return {"corpora": ["toy"], "models": [model], "conditions": [condition], **extra}


def test_layering_and_configuration_names(project):
    document = changed(
        corpora={"toy": {"max_length": 12, "lowercase_input": True, "epochs": 2, "margin": 9.0, "temperature": 0.5}},
        objectives={"margin": {"objective": "margin", "margin": 3.0}},
        grids=[
            grid("tiny", "real", "margin", fractions=[1.0, 0.25], overrides={"lr3e5": {"learning_rate": 3e-5, "epochs": 4}}),
            grid("logreg", "individual", "none", seeds=[42], overrides={"c2": {"C": 2}}),
        ],
    )
    specs = specs_for(project, document)
    assert [spec.configuration for spec in specs] == ["full-lr3e5"] * 2 + ["fraction_025-lr3e5"] * 2 + ["full-c2"]
    settings = specs[0].settings
    assert (settings["epochs"], settings["margin"], settings["temperature"]) == (4, 3.0, 0.5)
    assert (settings["learning_rate"], settings["precision"], settings["max_length"]) == (3e-5, "fp32", 12)
    assert specs[-1].settings["lr_C"] == 2.0 and specs[-1].seed == 42
    assert all(spec.lowercase for spec in specs)


def test_exponent_notation_is_a_float(project):
    path = write_campaign(project)
    path.write_text(path.read_text().replace("learning_rate: 0.01", "learning_rate: 2e-5"))
    assert "2e-5" in path.read_text()
    specs = expand(load_campaign(path, project.corpora_config))
    assert specs[-1].settings["learning_rate"] == 2e-5


@pytest.mark.parametrize(
    "document",
    [
        changed(grids=[grid("tiny", "individual", "margin")]),
        changed(grids=[grid("tiny", "real", "pairwise")]),
        changed(grids=[grid("logreg", "real", "none")]),
        changed(grids=[grid("logreg", "individual", "pairwise")]),
        changed(grids=[grid("pairlog", "individual", "pairwise")]),
        changed(grids=[grid("pairlog", "real", "ce")]),
        changed(grids=[grid("tiny", "real", "ce", overrides={"x": {"C": 1.0}})]),
        changed(grids=[grid("tiny", "real", "ce", unknown=1)]),
        changed(grids=[grid("tiny", "real", "ce"), grid("tiny", "real", "ce")]),
        changed(defaults={"learning_rate": "fast"}),
        changed(defaults={"seed": 1}),
        changed(extra=1),
        changed(corpora={"toy": {"max_length": 12, "external": ["toy"]}}),
    ],
)
def test_invalid_configurations_are_rejected(project, document):
    with pytest.raises(ConfigError):
        specs_for(project, document)


def test_repeated_yaml_keys_are_rejected(project):
    path = write_campaign(project)
    path.write_text(path.read_text() + "name: again\n")
    with pytest.raises(ConfigError):
        load_campaign(path, project.corpora_config)


def test_plan_and_pilot_matrix(project, capsys):
    assert plan.main(["--config", config_of(project)], project) == 0
    assert capsys.readouterr().out.startswith("6 runs (6 additional")
    specs = expand(load_campaign(CONFIG_DIR / "pilot.yaml", CONFIG_DIR / "corpora.yaml"))
    assert len(specs) == 46
    assert sum(spec.is_transformer for spec in specs) == 26
    contrastive = next(spec for spec in specs if spec.loss == "contrastive")
    assert (contrastive.settings["temperature"], contrastive.settings["relation_weight"]) == (0.3, 2.33)


def test_exploratory_mode_cannot_obtain_test_rows(project, monkeypatch):
    original = access._to_frame

    def guarded(rows):
        assert all(row["split"] != "test" for row in rows)
        return original(rows)

    def forbidden(*arguments):
        raise AssertionError("test loader reached")

    def forbid_whole_file(method):
        def checked(path, *arguments, **keywords):
            assert path.name != "examples.jsonl", "corpus read as a whole"
            return method(path, *arguments, **keywords)

        return checked

    monkeypatch.setattr(access, "_to_frame", guarded)
    monkeypatch.setattr(access, "load_test", forbidden)
    monkeypatch.setattr(schema, "read_examples", forbidden)
    for name in ("read_bytes", "read_text"):
        monkeypatch.setattr(Path, name, forbid_whole_file(getattr(Path, name)))
    assert launch(project) == 0
    runs, incomplete = load_runs(exploratory_root(project))
    assert len(runs) == 6 and not incomplete
    for item in runs:
        assert all(":validation" in name for name in item.predictions["example_id"])
        assert "fitted" not in item.metrics
    assert not project.official_dir.exists()


def test_development_loader_discards_each_test_line(project, monkeypatch):
    kept = []
    original = access._rows

    def spy(lines, splits, digest):
        rows = original(lines, splits, digest)
        kept.extend(row["split"] for row in rows)
        return rows

    monkeypatch.setattr(access, "_rows", spy)
    train, validation = access.load_development(project, "toy")
    assert (len(train), len(validation)) == (24, 12)
    assert set(kept) == {"train", "validation"} and len(kept) == 36
    assert not any("secret" in text for text in [*train["text"], *validation["text"]])


def test_authorization_cannot_be_forged(project):
    with pytest.raises(PreflightError):
        access.Authorization("commit", {})
    with pytest.raises(PreflightError):
        access.load_test(project, "toy", None)


def edit_config(project):
    write_campaign(project, changed(seeds=[13, 42]))
    commit(project)


def edit_source(project):
    (project.source_dir / "module.py").write_text("VALUE = 2\n")
    commit(project)


def edit_corpus(project):
    write_corpus(project, "toy_contrast", {"test": 5})


def edit_uv_lock(project):
    project.uv_lock.write_text("other\n")
    commit(project)


def edit_versions(project):
    path = project.root / "configs" / "official.lock.json"
    locked = json.loads(path.read_text())
    locked["versions"]["numpy"] = "0"
    path.write_text(json.dumps(locked))
    commit(project)


def untracked_file(project):
    (project.root / "notes.txt").write_text("dirty")


@pytest.mark.parametrize(
    "change, reason",
    [
        (edit_config, "config_sha256"),
        (edit_source, "sources_sha256"),
        (edit_corpus, "corpora_sha256"),
        (edit_uv_lock, "uv_lock_sha256"),
        (edit_versions, "versions"),
        (untracked_file, "not clean"),
    ],
)
def test_official_refuses_any_mismatch(project, change, reason, capsys):
    change(frozen(project))
    assert launch(project, "official") == 2
    assert reason in capsys.readouterr().out
    assert not project.official_dir.exists()


def test_official_requires_a_committed_lock(project, capsys):
    assert launch(project, "official") == 2
    assert "not frozen" in capsys.readouterr().out
    freeze.main(["--config", config_of(project)], project)
    assert launch(project, "official") == 2
    assert "not committed" in capsys.readouterr().out
    assert not project.official_dir.exists()


def test_official_run_and_resume_after_result_commits(project):
    frozen(project)
    assert launch(project, "official") == 0
    runs, incomplete = load_runs(official_root(project))
    assert not incomplete and len(runs) == 12
    assert verify_runs(official_root(project))["ok"]
    for item in runs:
        assert all(":test" in name for name in item.predictions["example_id"])
        assert "threshold" in item.metrics["fitted"]
        assert item.config["commit"] and item.runtime["commit"] == item.config["commit"]
        external = item.identity["corpus"] == "toy_contrast"
        assert item.config.get("trained_on") == ("toy" if external else None)
        assert str(project.root) not in json.dumps(item.runtime)
    (project.root / "README.md").write_text("docs")
    commit(project)
    before = {path: path.stat().st_mtime_ns for path in official_root(project).rglob("completed")}
    assert launch(project, "official") == 0
    assert before == {path: path.stat().st_mtime_ns for path in official_root(project).rglob("completed")}


def test_official_stops_on_fingerprint_mismatch(project, capsys):
    frozen(project)
    assert launch(project, "official", "--model", "logreg") == 0
    edit_source(project)
    frozen(project)
    assert launch(project, "official") == 4
    assert "another fingerprint" in capsys.readouterr().out
    assert not (official_root(project) / "toy" / "pt" / "tiny").exists()


def test_exploratory_resume_overwrite_and_leftovers(project, capsys):
    assert launch(project, "exploratory", "--model", "logreg") == 0
    parent = exploratory_root(project) / "toy/pt/logreg/individual/none/full"
    leftover = parent / ".seed_13.crash"
    other = parent / ".seed_99.crash"
    leftover.mkdir()
    other.mkdir()
    capsys.readouterr()
    assert launch(project, "exploratory", "--model", "logreg") == 0
    assert capsys.readouterr().out.count("skipped") == 2
    edit_source(project)
    assert launch(project, "exploratory", "--model", "logreg") == 4
    assert launch(project, "exploratory", "--model", "logreg", "--overwrite") == 0
    assert not leftover.exists() and other.exists()


def test_filters_and_limit(project):
    assert launch(project, "exploratory", "--device", "cpu", "--seed", "13", "--limit", "1") == 0
    assert launch(project, "exploratory", "--device", "cpu", "--seed", "13", "--limit", "1") == 0
    runs, _ = load_runs(exploratory_root(project))
    assert sorted((item.identity["model"], item.identity["seed"]) for item in runs) == [("logreg", 13), ("pairlog", 13)]


def test_baselines_never_touch_cuda_and_reuse_fits(project, monkeypatch):
    def forbidden(*arguments, **keywords):
        raise AssertionError("CUDA touched")

    for name in ("is_available", "init", "mem_get_info", "manual_seed_all", "empty_cache", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    fits = []
    original = execute.train_baseline
    monkeypatch.setattr(execute, "train_baseline", lambda *a: fits.append(a[0]) or original(*a))
    assert launch(project, "exploratory", "--device", "cpu") == 0
    assert fits == ["tfidf_logreg", "pairwise_logreg"]
    runs, _ = load_runs(exploratory_root(project))
    assert len(runs) == 4
    assert all(item.config["seed_dependent"] is False for item in runs)
    assert not (project.artifacts_dir / "gpu.lock").exists()


def test_transformer_run_on_cpu(project):
    assert launch(project, "exploratory", "--device", "gpu") == 0
    runs, _ = load_runs(exploratory_root(project))
    assert [item.identity["model"] for item in runs] == ["tiny", "tiny"]
    item = runs[0]
    assert item.runtime["optimizer_steps"] == 2 and item.runtime["examples_processed"] == 24
    assert item.runtime["best_epoch"] == 1 and item.runtime["device"] == "cpu"
    assert (item.path / "history.csv").exists()
    assert item.config["pairs_sha256"] and item.config["seed_dependent"]


def test_subsets_are_equal_across_strategies(project, monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", lambda texts, name, revision: np.eye(len(texts), dtype=np.float32))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    document = changed(
        grids=[
            {
                "corpora": ["toy"],
                "models": ["tiny"],
                "fractions": [0.5],
                "conditions": [{"strategy": name, "loss": "ce"} for name in ("individual", "random", "similarity", "real")],
            }
        ]
    )
    write_campaign(project, document)
    subsets = []
    original = execute.train_transformer_run

    def spy(spec, train, validation, pair_set):
        subsets.append((spec.seed, tuple(train["example_id"])))
        return original(spec, train, validation, pair_set)

    monkeypatch.setattr(execute, "train_transformer_run", spy)
    assert prepare_similarity.main(["--config", config_of(project), "--device", "cpu"], project) == 0
    assert launch(project) == 0
    by_seed = {seed: {ids for other, ids in subsets if other == seed} for seed in (13, 21)}
    assert all(len(found) == 1 for found in by_seed.values())
    assert by_seed[13] != by_seed[21]
    runs, _ = load_runs(exploratory_root(project))
    similarity = [item.config["similarity"] for item in runs if item.identity["strategy"] == "similarity"]
    assert all("mean_similarity_chosen" in record["diagnostics"] for record in similarity)


def test_runs_require_prepared_similarity(project, monkeypatch):
    def forbidden(*arguments):
        raise AssertionError("encoder loaded")

    monkeypatch.setattr(embeddings, "_encode", forbidden)
    write_campaign(project, changed(grids=[grid("pairlog", "similarity", "pairwise")]))
    assert launch(project) == 1
    failure = (project.artifacts_dir / "failures" / "toy.jsonl").read_text().splitlines()[0]
    assert "prepare_similarity" in json.loads(failure)["traceback"]


def test_failure_is_recorded_and_next_runs_proceed(project, monkeypatch):
    def broken(*arguments):
        raise RuntimeError("boom")

    monkeypatch.setattr(execute, "train_baseline", broken)
    assert launch(project) == 1
    entries = (project.artifacts_dir / "failures" / "toy.jsonl").read_text().splitlines()
    assert len(entries) == 4 and "boom" in json.loads(entries[0])["traceback"]
    assert len(load_runs(exploratory_root(project))[0]) == 2


def test_lowercasing_reaches_every_consumer(project, monkeypatch):
    seen = []
    baseline, transformer, similarity = execute.train_baseline, execute.train_classifier, inputs.compute_similarity

    def baseline_spy(name, train, validation, *rest):
        seen.extend([*train["text"], *validation["text"]])
        return baseline(name, train, validation, *rest)

    def transformer_spy(config, train, validation, pairs):
        seen.extend([*train["text"], *validation["text"]])
        return transformer(config, train, validation, pairs)

    def similarity_spy(train, **options):
        seen.extend(train["text"])
        return similarity(train, **options)

    monkeypatch.setattr(execute, "train_baseline", baseline_spy)
    monkeypatch.setattr(execute, "train_classifier", transformer_spy)
    monkeypatch.setattr(inputs, "compute_similarity", similarity_spy)
    monkeypatch.setattr(embeddings, "_encode", lambda texts, name, revision: np.eye(len(texts), dtype=np.float32))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    document = changed(
        corpora={"toy": {"max_length": 12, "lowercase_input": True}},
        grids=[*CAMPAIGN["grids"], grid("tiny", "similarity", "ce")],
    )
    write_campaign(project, document)
    stored = (project.processed_dir / "toy" / "examples.jsonl").read_text()
    assert prepare_similarity.main(["--config", config_of(project), "--device", "cpu"], project) == 0
    assert launch(project) == 0
    assert seen and all(text == text.lower() for text in seen)
    assert (project.processed_dir / "toy" / "examples.jsonl").read_text() == stored


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_signal_leaves_no_partial_result(project, monkeypatch, number):
    monkeypatch.setattr(execute, "train_baseline", lambda *a: os.kill(os.getpid(), number))
    assert launch(project) == 128 + number
    assert not list(exploratory_root(project).rglob("*seed_*"))


def test_signals_are_deferred_while_writing():
    guard = SignalGuard()
    finished = []
    with guard.installed(), pytest.raises(Interrupted):
        with guard.deferred():
            os.kill(os.getpid(), signal.SIGTERM)
            finished.append(True)
    assert finished


def test_busy_gpu_stops_the_campaign(project, monkeypatch, capsys):
    def busy(self):
        raise GpuError("Other processes use 3.0 GiB of GPU memory")

    monkeypatch.setattr(gpu.GpuGuard, "check", busy)
    assert launch(project) == 3
    assert "3.0 GiB" in capsys.readouterr().out
    assert len(load_runs(exploratory_root(project))[0]) == 4
    assert not (project.artifacts_dir / "failures").exists()


def test_held_gpu_lock_stops_the_campaign(project):
    project.artifacts_dir.mkdir()
    with (project.artifacts_dir / "gpu.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert launch(project, "exploratory", "--device", "gpu") == 3


def test_gpu_guard_limits_foreign_memory(monkeypatch):
    monkeypatch.undo()
    gibibyte = 1024**3
    state = {"used": gibibyte // 2, "initialized": False}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (32 * gibibyte - state["used"] - gibibyte, 32 * gibibyte))
    monkeypatch.setattr(gpu, "smi_used_bytes", lambda: state["used"])
    guard = gpu.GpuGuard()
    guard.check()
    state["initialized"] = True
    guard.check()
    state["used"] = 3 * gibibyte
    with pytest.raises(GpuError):
        guard.check()
    state["initialized"] = False
    with pytest.raises(GpuError):
        gpu.GpuGuard().check()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(GpuError):
        gpu.GpuGuard().check()

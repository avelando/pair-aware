import copy
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import BertConfig, BertModel, BertTokenizer

from pair_aware.experiments import access, campaign_state, execute, freeze, gpu, plan, prepare_pairs, resources, run
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError, ConfigError, GpuError, PreflightError
from pair_aware.experiments.hashing import file_sha256
from pair_aware.experiments.manifest import manifest_path
from pair_aware.experiments.matrix import expand
from pair_aware.experiments.preflight import lock_path
from pair_aware.experiments.project import Project
from pair_aware.experiments.signals import Interrupted, SignalGuard
from pair_aware.experiments.testreport import report_identity
from pair_aware.pairing import embeddings
from pair_aware.paths import CONFIG_DIR
from pair_aware.results import load_runs, run_directory
from pair_aware.results.layout import COMPLETED_FILE
from pair_aware.results.summarize import summarize
from pair_aware.results.verify import verify_runs
from pair_aware.schema import rows_signature

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "xx", "yy", "zz", "secret"]
SPLIT_PAIRS = {"train": 12, "validation": 6, "test": 6}


def grid(model, strategy, loss, **extra):
    condition = {"strategy": strategy, "loss": loss}
    return {"corpora": ["toy"], "models": [model], "conditions": [condition], **extra}


CAMPAIGN: dict = {
    "name": "toy",
    "seeds": [13, 21],
    "corpora": {"toy": {"max_length": 12, "external": ["imdb_contrast"]}},
    "models": {
        "logreg": {"baseline": "tfidf_logreg", "corpora": ["toy"]},
        "pairlog": {"baseline": "pairwise_logreg", "corpora": ["toy"]},
        "tiny": {"name": "tiny", "revision": "a" * 40, "corpora": ["toy"]},
    },
    "defaults": {"epochs": 1, "learning_rate": 1e-2, "precision": "fp32"},
    "objectives": {
        "ce": {"objective": "ce"},
        "margin": {"objective": "margin"},
        "contrastive": {"objective": "contrastive"},
    },
    "grids": [
        grid("logreg", "individual", "none"),
        grid("pairlog", "real", "pairwise"),
        grid("tiny", "real", "margin"),
    ],
}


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
    hashes, signatures = {}, {}
    for split, rows in splits.items():
        directory = project.evaluation_dir if split == "test" else project.development_dir
        path = directory / corpus / f"{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        content = corpus_rows(corpus, {split: rows})
        path.write_text("".join(json.dumps(row) + "\n" for row in content))
        signatures[split] = rows_signature(pd.DataFrame(content))
        hashes[split] = file_sha256(path)
    manifest: dict = {"partition_sha256": hashes, "rows_sha256": signatures}
    if corpus == "imdb_contrast":
        manifest["edited_example_ids"] = [f"{corpus}:test{pair:02d}{pair % 2}" for pair in range(splits["test"])]
        manifest["reference_test_overlap_example_ids"] = [f"{corpus}:test001", f"{corpus}:test000"]
    project.manifest_dir.mkdir(parents=True, exist_ok=True)
    (project.manifest_dir / f"{corpus}.json").write_text(json.dumps(manifest))


def git(project, *arguments):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "-C", str(project.root), *identity, *arguments], check=True, capture_output=True)


def commit(project, message="change", push=True):
    git(project, "add", "-A")
    git(project, "commit", "-m", message)
    if push:
        git(project, "push", "-q", "origin", "main")


def write_campaign(project, document=CAMPAIGN):
    document = copy.deepcopy(document)
    if "tiny" in document["models"]:
        document["models"]["tiny"]["name"] = str(project.artifacts_dir / "tiny")
    path = project.root / "configs" / "official.yaml"
    path.write_text(yaml.safe_dump(document))
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    project = Project(root)
    project.source_dir.mkdir(parents=True)
    project.corpora_config.parent.mkdir(parents=True)
    project.containerfile.parent.mkdir()
    project.containerfile.write_text("FROM scratch\n")
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (project.source_dir / "module.py").write_text("VALUE = 1\n")
    project.uv_lock.write_text("lock\n")
    (root / ".gitignore").write_text("/data/\n/artifacts/\n")
    corpora = {
        "toy": {"language": "pt", "lowercase_input": True},
        "imdb_contrast": {"language": "pt", "evaluation_for": "toy"},
    }
    project.corpora_config.write_text(yaml.safe_dump({"corpora": corpora}))
    write_corpus(project, "toy", SPLIT_PAIRS)
    write_corpus(project, "imdb_contrast", {"test": 4})
    model = project.artifacts_dir / "tiny"
    model.mkdir(parents=True)
    BertModel(
        BertConfig(
            vocab_size=len(WORDS),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
        ),
        add_pooling_layer=False,
    ).save_pretrained(model)
    BertTokenizer(vocab={word: index for index, word in enumerate(WORDS)}).save_pretrained(model)
    monkeypatch.setattr(embeddings, "_encode", lambda texts: np.eye(len(texts), dtype=np.float32))
    write_campaign(project)
    git(project, "init", "-q", "-b", "main")
    origin = tmp_path / "origin.git"
    git(project, "init", "--bare", "-q", str(origin))
    git(project, "remote", "add", "origin", str(origin))
    commit(project)
    return project


def config_of(project):
    return project.root / "configs" / "official.yaml"


def launch(project, mode="exploratory", *extra):
    return run.main(["--config", str(config_of(project)), "--mode", mode, *extra], project)


def prepare(project):
    assert prepare_pairs.main(["--config", str(config_of(project))], project) == 0


def report(project, **overrides):
    path = project.artifacts_dir / "test-report.json"
    path.write_text(json.dumps({**report_identity(project), "exit_code": 0, **overrides}))


def frozen(project):
    prepare(project)
    assert freeze.main(["--config", str(config_of(project))], project) == 0
    commit(project, "freeze")
    report(project)


def exploratory_root(project):
    return project.artifacts_dir / "exploratory" / "toy"


def official_root(project):
    return project.official_dir / "runs"


def state_root(project):
    return project.artifacts_dir / "campaigns" / "toy-cpu"


def events(project):
    return [json.loads(line) for line in (state_root(project) / "events.jsonl").read_text().splitlines()]


def state(project):
    return json.loads((state_root(project) / "state.json").read_text())


def specs_for(project, document):
    return expand(load_campaign(write_campaign(project, document), project.corpora_config))


def changed(**sections):
    document = copy.deepcopy(CAMPAIGN)
    document.update(sections)
    return document


def test_layering_and_configuration_names(project):
    document = changed(
        corpora={"toy": {"max_length": 12, "epochs": 2, "margin": 9.0, "temperature": 0.5}},
        objectives={"margin": {"objective": "margin", "margin": 3.0}},
        grids=[
            grid(
                "tiny",
                "real",
                "margin",
                fractions=[1.0, 0.25],
                overrides={"lr3e5": {"learning_rate": 3e-5, "epochs": 4}},
            ),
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
    assert specs[-1].settings["lowercase"] is True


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


def test_plan_counts_and_strategies(project, capsys):
    assert plan.main(["--config", str(config_of(project))], project) == 0
    assert capsys.readouterr().out.startswith("3 conditions, 4 fits, 8 official evaluations")
    strategies = ("individual", "balanced", "random", "random_dynamic", "real", "similarity", "dissimilarity")
    specs = specs_for(project, changed(grids=[grid("tiny", name, "contrastive") for name in strategies]))
    assert {spec.strategy for spec in specs} == set(strategies)
    assert len(specs) == 14 and all(spec.seed_dependent for spec in specs)
    baseline = {
        "name": "pun-baseline",
        "seeds": [13, 21],
        "corpora": {"puntuguese": {"max_length": 12}},
        "models": {"linear": {"baseline": "tfidf_linear_svm", "corpora": ["puntuguese"]}},
        "grids": [
            {
                "corpora": ["puntuguese"],
                "models": ["linear"],
                "conditions": [{"strategy": "individual", "loss": "none"}],
            }
        ],
    }
    path = write_campaign(project, baseline)
    (spec,) = expand(load_campaign(path, CONFIG_DIR / "corpora.yaml"))
    assert not spec.lowercase and spec.settings["lowercase"] is True
    assert spec.seed == 13 and not spec.seed_dependent


def test_exploratory_mode_refuses_visible_evaluation(project, monkeypatch, capsys):
    prepare(project)

    def forbidden(*args, **kwargs):
        raise AssertionError("test loader reached")

    monkeypatch.setattr(access, "load_test", forbidden)
    assert launch(project) == 2
    assert "data/evaluation to be absent" in capsys.readouterr().out
    assert launch(project, "exploratory", "--allow-visible-evaluation") == 0
    shutil.rmtree(project.evaluation_dir)
    assert launch(project, "exploratory", "--cpu-transformers") == 0
    runs, incomplete = load_runs(exploratory_root(project))
    assert len(runs) == 4 and not incomplete
    for item in runs:
        assert all(":validation" in name for name in item.predictions["example_id"])
        assert "fitted" not in item.metrics
    assert not project.official_dir.exists()


def test_authorization_is_bound_to_the_process_and_metadata(project, monkeypatch):
    with pytest.raises(PreflightError, match="authorization"):
        access.load_test(project, "toy", None)
    frozen(project)
    specs = expand(load_campaign(config_of(project), project.corpora_config))
    auth, _, _ = access.authorize(project, config_of(project), specs, official_root(project), "cpu", gpu.GpuGuard())
    assert set(access.load_test(project, "toy", auth)["split"]) == {"test"}
    with monkeypatch.context() as patch:
        patch.setattr(access.os, "getpid", lambda: auth.pid + 1)
        with pytest.raises(PreflightError, match="another process"):
            access.load_test(project, "toy", auth)
    manifest_path(config_of(project)).write_text("{}")
    with pytest.raises(PreflightError, match="changed after preflight"):
        access.load_test(project, "toy", auth)


def change_file(project, target):
    path = project.root / target
    path.write_text(path.read_text() + "\n")
    commit(project)
    report(project)


@pytest.mark.parametrize(
    "target, reason",
    [
        ("configs/official.yaml", "config_sha256"),
        ("configs/corpora.yaml", "corpora_config_sha256"),
        ("src/module.py", "sources_sha256"),
        ("uv.lock", "uv_lock_sha256"),
        ("containers/Containerfile", "containerfile_sha256"),
        ("pyproject.toml", "pyproject_sha256"),
    ],
)
def test_official_refuses_changed_frozen_files(project, target, reason, capsys):
    frozen(project)
    change_file(project, target)
    assert launch(project, "official") == 2
    assert reason in capsys.readouterr().out
    assert not official_root(project).exists()


def test_official_refuses_wrong_branch_unpublished_head_and_dirty_tree(project, capsys):
    frozen(project)
    git(project, "switch", "-c", "other")
    assert launch(project, "official") == 2
    assert "branch main" in capsys.readouterr().out
    git(project, "switch", "main")
    (project.root / "notes.txt").write_text("unpublished")
    commit(project, push=False)
    assert launch(project, "official") == 2
    assert "origin/main" in capsys.readouterr().out
    git(project, "push", "origin", "main")
    (project.root / "notes.txt").write_text("dirty")
    assert launch(project, "official") == 2
    assert "not clean" in capsys.readouterr().out


def test_official_requires_committed_lock_and_matching_manifest(project, capsys):
    assert launch(project, "official") == 2
    assert "Frozen lock is missing" in capsys.readouterr().out
    prepare(project)
    freeze.freeze(project, config_of(project))
    assert launch(project, "official") == 2
    assert "Frozen lock is not committed" in capsys.readouterr().out
    git(project, "add", str(lock_path(config_of(project))))
    git(project, "commit", "-m", "lock only")
    git(project, "push", "origin", "main")
    assert launch(project, "official") == 2
    assert "Fit manifest is not committed" in capsys.readouterr().out
    commit(project)
    change_file(project, manifest_path(config_of(project)))
    assert launch(project, "official") == 2
    assert "fit manifest hash do not match" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"commit": "other"}, "commit"),
        ({"source_sha256": "other"}, "source hash"),
        ({"tests_sha256": "other"}, "suite hash"),
        ({"exit_code": 1}, "failing suite"),
    ],
)
def test_official_refuses_bad_test_reports(project, change, reason, capsys):
    frozen(project)
    report(project, **change)
    assert launch(project, "official") == 2
    error = capsys.readouterr().out
    assert "Test report" in error and reason in error


def test_testreport_runs_pytest_and_records_failure(project):
    tests = project.root / "tests"
    tests.mkdir()
    path = tests / "test_example.py"
    for value, expected in ((1, 0), (2, 1)):
        path.write_text(f"def test_value():\n    assert {value} == 1\n")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; from pair_aware.experiments.project import Project; "
                    "from pair_aware.experiments.testreport import main; raise SystemExit(main(Project(Path.cwd())))"
                ),
            ],
            cwd=project.root,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == expected, completed.stderr
        document = json.loads((project.artifacts_dir / "test-report.json").read_text())
        assert document == {**report_identity(project), "exit_code": expected}


@pytest.mark.parametrize(
    "method, reason",
    [("free_disk", "free disk"), ("available_memory", "container memory")],
)
def test_official_refuses_insufficient_resources(project, monkeypatch, method, reason, capsys):
    frozen(project)
    monkeypatch.setattr(resources, method, lambda *args: 0)
    assert launch(project, "official") == 2
    assert reason in capsys.readouterr().out


def test_official_refuses_busy_gpu_and_gpu_lock(project, monkeypatch, capsys):
    frozen(project)

    def busy(self):
        raise GpuError("Other processes use 3.0 GiB of GPU memory")

    monkeypatch.setattr(gpu.GpuGuard, "check", busy)
    assert launch(project, "official", "--device", "gpu") == 3
    assert "3.0 GiB" in capsys.readouterr().out
    with (project.artifacts_dir / "gpu.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert launch(project, "official", "--device", "gpu") == 3
        assert "gpu.lock" in capsys.readouterr().out


def test_official_refuses_versions_partitions_and_pairs(project, capsys):
    frozen(project)
    lock = lock_path(config_of(project))
    original = lock.read_bytes()
    document = json.loads(original)
    document["versions"]["numpy"] = "0"
    lock.write_text(json.dumps(document))
    commit(project)
    report(project)
    assert launch(project, "official") == 2
    assert "versions" in capsys.readouterr().out
    lock.write_bytes(original)
    commit(project)
    report(project)
    path = project.evaluation_dir / "imdb_contrast" / "test.jsonl"
    contents = path.read_bytes()
    path.write_bytes(contents + b"\n")
    assert launch(project, "official") == 2
    assert "Test partition hash mismatch for imdb_contrast" in capsys.readouterr().out
    path.write_bytes(contents)
    path = project.development_dir / "toy" / "validation.jsonl"
    contents = path.read_bytes()
    path.write_bytes(contents + b"\n")
    assert launch(project, "official") == 2
    assert "Partition hash mismatch for toy/validation" in capsys.readouterr().out
    path.write_bytes(contents)
    pairfile = next(project.pair_store.glob("*/pairs.csv"))
    pairfile.unlink()
    assert launch(project, "official") == 2
    assert "Frozen pair artifact mismatch" in capsys.readouterr().out


def test_miniature_official_campaign_kill_resume_verify_and_summarize(project, monkeypatch):
    frozen(project)
    path = manifest_path(config_of(project))
    document = json.loads(path.read_text())
    assert document["totals"] == {"conditions": 3, "fits": 4, "evaluations": 8}
    assert [fit["seed"] for fit in document["fits"] if fit["deterministic"]] == [13, 13]
    expected = [fit["settings"]["identity"]["model"] for fit in document["fits"]]
    original = execute.train_baseline

    def kill_on_pairwise(name, *args):
        if name == "pairwise_logreg":
            os.kill(os.getpid(), signal.SIGTERM)
        return original(name, *args)

    with monkeypatch.context() as patch:
        patch.setattr(execute, "train_baseline", kill_on_pairwise)
        assert launch(project, "official", "--cpu-transformers") == 128 + signal.SIGTERM
    assert state(project)["status"] == "interrupted"
    assert state(project)["done"] == 1
    plan_document = json.loads((state_root(project) / "plan.json").read_text())
    assert plan_document["campaign_id"] == state(project)["campaign_id"]
    assert [item["model"] for item in plan_document["runs"]] == expected
    assert set(plan_document["runs"][0]) == {"corpus", "model", "configuration", "strategy", "loss", "seed", "fraction"}
    assert [event["event"] for event in events(project)] == ["running", "run_finished", "interrupted"]
    root = official_root(project)
    before = {path: path.stat().st_mtime_ns for path in root.rglob(COMPLETED_FILE)}
    monkeypatch.setattr(embeddings, "_encode", lambda *args: pytest.fail("encoder reached during official run"))
    assert launch(project, "official", "--cpu-transformers") == 0
    for marker, mtime in before.items():
        assert marker.stat().st_mtime_ns == mtime
    assert [event["event"] for event in events(project)] == [
        "running",
        "run_skipped",
        "run_finished",
        "run_finished",
        "run_finished",
        "finished",
    ]
    assert next(event for event in events(project) if event["event"] == "run_skipped")["seconds"] > 0
    assert (state(project)["done"], state(project)["skipped"], state(project)["failed"], state(project)["total"]) == (
        3,
        1,
        0,
        4,
    )
    val = project.artifacts_dir / "validation_predictions"
    acceptance = verify_runs(root, document, val)
    assert acceptance["ok"], acceptance
    runs, incomplete = load_runs(root)
    assert len(runs) == 8 and not incomplete and len(list(val.glob("*.csv"))) == 4
    assert all(run.config["commit"] == run.runtime["commit"] for run in runs)
    for item in runs:
        assert set(item.runtime["inference_seconds"]) == {"validation", "toy", "imdb_contrast"}
        assert item.config["threshold"]["value"] == item.metrics["fitted"]["threshold"]
        if item.identity["corpus"] == "imdb_contrast":
            assert item.config["trained_on"] == "toy"
            assert {name: metrics["n_examples"] for name, metrics in item.metrics["subsets"].items()} == {
                "edited": 4,
                "outside_reference_test_overlap": 6,
            }
        if item.identity["model"] == "tiny":
            assert item.runtime["optimizer_steps"] == item.runtime["optimizer_steps_at_best"] == 2
            assert item.runtime["examples_processed"] == item.runtime["examples_at_best"] == 24
            assert item.runtime["tokens_processed"] == item.runtime["tokens_at_best"]
            assert item.runtime["tokens_processed"] > 24
            assert (item.path / "history.csv").exists()
    summary = project.official_dir / "summary"
    assert summarize(root, summary)["n_runs"] == 8
    for axis in ("strategy", "loss", "linear", "fraction"):
        assert (summary / f"comparison_{axis}_toy_pt.md").is_file()
    assert len(pd.read_csv(summary / "fit_costs.csv")) == 4
    assert len(pd.read_csv(summary / "inference_costs.csv")) == 12
    margins = pd.read_csv(summary / "native_score_margins.csv")
    assert set(margins["model_family"]) == {"logreg", "transformer"}


def test_official_stops_on_corruption_unless_quarantining(project, capsys):
    frozen(project)
    assert launch(project, "official", "--model", "logreg") == 0
    path = next(official_root(project).rglob("metrics.json"))
    path.write_text("{}")
    assert launch(project, "official", "--model", "logreg") == 4
    assert "Corrupted run" in capsys.readouterr().out
    assert path.read_text() == "{}"
    assert launch(project, "official", "--model", "logreg", "--quarantine") == 0
    assert (project.artifacts_dir / "quarantine").is_dir()
    assert len(load_runs(official_root(project))[0]) == 2


def test_official_stops_if_sources_change_during_a_fit(project, monkeypatch, capsys):
    frozen(project)
    original = run.execute

    def changed_sources(*args):
        result = original(*args)
        (project.source_dir / "module.py").write_text("VALUE = 2\n")
        return result

    monkeypatch.setattr(run, "execute", changed_sources)
    assert launch(project, "official") == 2
    assert "Sources changed after preflight" in capsys.readouterr().out
    assert not list(official_root(project).rglob(COMPLETED_FILE))


def test_filters_limit_and_drain(project, monkeypatch):
    prepare(project)
    original = execute.train_baseline

    def drain(*args):
        (state_root(project) / "control").write_text("drain\n")
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(execute, "train_baseline", drain)
        assert launch(project, "exploratory", "--allow-visible-evaluation", "--seed", "13") == 0
    assert state(project)["status"] == "drained"
    assert (state(project)["done"], state(project)["total"]) == (1, 2)
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--seed", "13", "--limit", "1") == 0
    assert state(project)["status"] == "finished"
    assert (state(project)["done"], state(project)["skipped"]) == (1, 1)


def test_cpu_baselines_use_one_fit_per_condition_and_never_touch_cuda(project, monkeypatch):
    prepare(project)

    def forbidden(*arguments, **keywords):
        raise AssertionError("CUDA touched")

    for name in ("is_available", "init", "mem_get_info", "manual_seed_all", "empty_cache", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    fits = []
    original = execute.train_baseline

    def spy(name, *arguments):
        fits.append(name)
        return original(name, *arguments)

    monkeypatch.setattr(execute, "train_baseline", spy)
    assert launch(project, "exploratory", "--allow-visible-evaluation") == 0
    assert fits == ["tfidf_logreg", "pairwise_logreg"]
    runs, _ = load_runs(exploratory_root(project))
    assert len(runs) == 2 and all(item.config["deterministic"] for item in runs)
    assert not (project.artifacts_dir / "gpu.lock").exists()


def test_pair_preparation_is_resumable_uses_full_training_and_prepares_fold_tables(project, monkeypatch):
    strategies = ("individual", "balanced", "random", "random_dynamic", "similarity", "dissimilarity", "real")
    write_campaign(
        project,
        changed(
            defaults={**CAMPAIGN["defaults"], "epochs": 2},
            grids=[grid("tiny", name, "contrastive", fractions=[0.5]) for name in strategies]
            + [grid("pairlog", "random_dynamic", "pairwise", fractions=[0.5])],
        ),
    )
    seen = []
    original = prepare_pairs.ensure_embeddings

    def ensures(texts, store):
        seen.append(texts)
        return original(texts, store)

    monkeypatch.setattr(prepare_pairs, "ensure_embeddings", ensures)
    prepare(project)
    assert len(seen) == 1 and len(seen[0]) == 24 and all(text == text.lower() for text in seen[0])
    prepared = {path: path.stat().st_mtime_ns for path in project.pair_store.glob("*/pairs.csv")}
    assert len(prepared) > 10
    monkeypatch.setattr(embeddings, "_encode", lambda *args: pytest.fail("encoder called for prepared texts"))
    prepare(project)
    assert prepared == {path: path.stat().st_mtime_ns for path in prepared}
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--cpu-transformers", "--seed", "13") == 0
    runs, _ = load_runs(exploratory_root(project))
    assert len(runs) == 8
    assert len({item.config["train_ids"]["sha256"] for item in runs}) == 1
    for item in runs:
        if item.identity["strategy"] == "random_dynamic":
            pairs = pd.read_csv(exploratory_root(project) / item.config["pair_tables"][0]["path"])
            expected_epochs = [1, 2] if item.identity["model"] == "tiny" else [1]
            assert sorted(pairs["epoch"].unique()) == expected_epochs
        if item.identity["model"] == "pairlog":
            assert len(item.config["pair_tables"]) == 6
            assert item.config["baseline_record"]["calibration"]["folds"] == 5


def test_runs_require_prepared_pairs(project, monkeypatch):
    monkeypatch.setattr(embeddings, "_encode", lambda *args: pytest.fail("encoder reached during run"))
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--model", "pairlog") == 1
    assert "prepare_pairs --config FILE" in events(project)[1]["message"]


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_signal_leaves_no_partial_result(project, monkeypatch, number):
    monkeypatch.setattr(execute, "train_baseline", lambda *a: os.kill(os.getpid(), number))
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--model", "logreg") == 128 + number
    assert state(project)["status"] == "interrupted"
    assert not list(exploratory_root(project).rglob("*seed_*"))


def test_signals_are_deferred_while_writing():
    guard = SignalGuard()
    finished = []
    with guard.installed(), pytest.raises(Interrupted), guard.deferred():
        os.kill(os.getpid(), signal.SIGTERM)
        finished.append(True)
    assert finished


def test_failure_is_recorded_next_runs_proceed_and_three_consecutive_stop(project, monkeypatch):
    write_campaign(
        project,
        changed(
            seeds=[13, 21, 42, 101],
            grids=[grid("logreg", "individual", "none"), grid("pairlog", "real", "pairwise", fractions=[0.5])],
        ),
    )
    prepare(project)
    original = execute.train_baseline

    def broken(name, *arguments):
        if name == "pairwise_logreg":
            raise RuntimeError("boom")
        return original(name, *arguments)

    monkeypatch.setattr(execute, "train_baseline", broken)
    assert launch(project, "exploratory", "--allow-visible-evaluation") == 1
    assert state(project)["status"] == "failed"
    assert (state(project)["done"], state(project)["failed"], state(project)["total"]) == (1, 3, 5)
    assert "Three consecutive" in state(project)["message"]
    assert all(run["message"] == "RuntimeError: boom" for run in events(project) if run["event"] == "run_failed")
    assert len(load_runs(exploratory_root(project))[0]) == 1


def test_heartbeat_progress_and_device_lock(project, monkeypatch):
    prepare(project)
    monkeypatch.setattr(campaign_state, "HEARTBEAT_SECONDS", 0.01)
    original = run.execute

    def slow(context, spec, pending, fit, progress, commit_id):
        progress({"phase": "validation", "epoch": 1, "epochs": 1, "step": 2, "steps": 2})
        first = (state_root(project) / "state.json").stat().st_mtime_ns
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and (state_root(project) / "state.json").stat().st_mtime_ns == first:
            time.sleep(0.01)
        assert (state_root(project) / "state.json").stat().st_mtime_ns > first
        assert state(project)["current"]["phase"] == "validation"
        with (
            pytest.raises(CampaignError, match="Campaign device is locked"),
            campaign_state.campaign_lock(state_root(project)),
        ):
            pytest.fail("campaign lock acquired twice")
        with campaign_state.campaign_lock(state_root(project).with_name("toy-gpu")):
            assert state(project)["current"]["step"] == 2
        return original(context, spec, pending, fit, progress, commit_id)

    monkeypatch.setattr(run, "execute", slow)
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--model", "logreg") == 0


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


def test_freeze_is_reproducible_without_opening_evaluation(project, monkeypatch):
    prepare(project)
    shutil.rmtree(project.evaluation_dir)

    def forbidden(*args, **kwargs):
        pytest.fail("test loader reached during freeze")

    monkeypatch.setattr(access, "load_test", forbidden)
    config = config_of(project)
    assert freeze.freeze(project, config) == {"conditions": 3, "fits": 4, "evaluations": 8}
    paths = [lock_path(config), manifest_path(config)]
    initial = [path.read_bytes() for path in paths]
    freeze.freeze(project, config)
    assert [path.read_bytes() for path in paths] == initial


def test_official_requires_test_report_and_pinned_model(project, capsys):
    frozen(project)
    (project.artifacts_dir / "test-report.json").unlink()
    assert launch(project, "official") == 2
    assert "Test report is missing" in capsys.readouterr().out
    document = copy.deepcopy(CAMPAIGN)
    document["models"]["tiny"]["revision"] = "main"
    write_campaign(project, document)
    assert freeze.main(["--config", str(config_of(project))], project) == 2
    assert "pinned 40-character revision" in capsys.readouterr().out


def test_refrozen_sources_make_official_runs_incompatible(project, capsys):
    frozen(project)
    assert launch(project, "official", "--model", "logreg") == 0
    (project.source_dir / "module.py").write_text("VALUE = 2\n")
    commit(project)
    frozen(project)
    assert launch(project, "official", "--model", "logreg") == 4
    assert "Incompatible run" in capsys.readouterr().out


def test_official_resumes_interrupted_staging_directories(project):
    frozen(project)
    spec = expand(load_campaign(config_of(project), project.corpora_config))[0]
    parent = run_directory(official_root(project), spec.identity()).parent
    staging = parent / ".seed_13.terminated_during_publication"
    staging.mkdir(parents=True)
    (staging / "config.json").write_text("{}")
    assert launch(project, "official", "--model", "logreg") == 0
    assert not staging.exists()
    assert len(load_runs(official_root(project))[0]) == 2


def test_exploratory_resume_rejects_fits_made_with_other_pairs(project, capsys):
    prepare(project)
    assert launch(project, "exploratory", "--allow-visible-evaluation") == 0
    assert launch(project, "exploratory", "--allow-visible-evaluation") == 0
    assert state(project)["skipped"] == state(project)["total"]
    run = next(run for run in load_runs(exploratory_root(project))[0] if run.config["pair_tables"])
    record = project.pair_store / run.config["pair_artifacts"][0]["key"] / "record.json"
    record.write_text(record.read_text() + " ")
    capsys.readouterr()
    assert launch(project, "exploratory", "--allow-visible-evaluation") != 0
    assert "Incompatible run" in capsys.readouterr().out


def test_missing_cached_table_fails_even_when_embeddings_are_present(project, monkeypatch, capsys):
    prepare(project)
    missing = next(project.pair_store.glob("*/pairs.csv"))
    missing.unlink()
    monkeypatch.setattr(embeddings, "_encode", lambda *args: pytest.fail("encoder reached outside preparation"))
    assert launch(project, "exploratory", "--allow-visible-evaluation", "--model", "pairlog") == 1
    assert "prepare_pairs --config FILE" in events(project)[1]["message"]
    assert not missing.exists()
    assert freeze.main(["--config", str(config_of(project))], project) == 2
    assert "prepare_pairs --config FILE" in capsys.readouterr().out
    assert not missing.exists()
    prepare(project)
    assert missing.is_file()


def test_deterministic_condition_is_deduplicated_across_seed_grids(project):
    specs = specs_for(
        project,
        changed(
            grids=[
                grid("logreg", "individual", "none", seeds=[21]),
                grid("logreg", "individual", "none", seeds=[13]),
                grid("pairlog", "random", "pairwise", seeds=[21]),
                grid("pairlog", "random", "pairwise", seeds=[13]),
            ]
        ),
    )
    assert [(spec.model, spec.seed) for spec in specs] == [("logreg", 21), ("pairlog", 21), ("pairlog", 13)]


def test_supplementary_campaign_is_frozen_verified_and_kept_apart(project, capsys):
    source = config_of(project)
    path = source.parent / "supplementary" / "extra.yaml"
    path.parent.mkdir()
    document = yaml.safe_load(source.read_text()) | {"name": "extra"}
    path.write_text(yaml.safe_dump(document))
    options = ["--config", str(path), "--model", "logreg", "--mode"]
    assert prepare_pairs.main(["--config", str(path)], project) == 0
    assert freeze.main(["--config", str(path)], project) == 0
    commit(project, "freeze")
    report(project)
    assert run.main([*options, "official"], project) == 2
    assert "cannot run in official mode" in capsys.readouterr().out
    assert launch(project, "supplementary") == 2
    assert run.main([*options, "supplementary"], project) == 0
    assert not project.official_dir.exists()
    root = project.supplementary_dir / "extra" / "runs"
    runs, incomplete = load_runs(root)
    assert not incomplete
    assert {item.config["mode"] for item in runs} == {"supplementary"}
    planned = json.loads(manifest_path(path).read_text())
    planned["fits"] = [fit for fit in planned["fits"] if fit["model"] == "logreg"]
    verified = verify_runs(root, planned, project.artifacts_dir / "validation_predictions")
    assert not verified["incompatible"] and not verified["corrupted"]
    assert run.main([*options, "supplementary"], project) == 0


def test_external_sets_without_pairs_have_only_classification_metrics(project):
    known = yaml.safe_load(project.corpora_config.read_text())
    known["external"] = {"loose": {"language": "en", "evaluation_for": "toy"}}
    project.corpora_config.write_text(yaml.safe_dump(known))
    write_corpus(project, "loose", {"test": 5})
    path = project.evaluation_dir / "loose" / "test.jsonl"
    rows = [json.loads(line) | {"pair_type": "none"} for line in path.read_text().splitlines()]
    rows = [row | {"pair_id": row["example_id"], "group_id": row["example_id"]} for row in rows]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = {
        "partition_sha256": {"test": file_sha256(path)},
        "rows_sha256": {"test": rows_signature(pd.DataFrame(rows))},
    }
    (project.manifest_dir / "loose.json").write_text(json.dumps(manifest))
    corpora = {"toy": {"max_length": 12, "external": ["imdb_contrast", "loose"]}}
    document = changed(corpora=corpora, grids=[grid("logreg", "individual", "none")])
    document["models"] = {"logreg": document["models"]["logreg"]}
    write_campaign(project, document)
    frozen(project)
    assert launch(project, "official") == 0
    planned = json.loads(manifest_path(config_of(project)).read_text())
    assert verify_runs(official_root(project), planned, project.artifacts_dir / "validation_predictions")["ok"]
    found = {item.identity["corpus"]: item for item in load_runs(official_root(project))[0]}
    assert found["loose"].config["trained_on"] == "toy"
    assert found["loose"].identity["language"] == "en"
    assert {"f1_macro", "roc_auc", "fitted"} <= found["loose"].metrics.keys()
    assert not {"pairwise_accuracy", "pair_exact_match", "n_pairs"} & found["loose"].metrics.keys()
    assert "pairwise_accuracy" in found["toy"].metrics
    assert summarize(official_root(project), project.official_dir / "summary")["n_runs"] == 3

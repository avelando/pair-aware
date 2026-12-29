import json
import os

import progress
import pytest

from pair_aware.experiments.matrix import RunSpec
from pair_aware.results import run_directory

NOW = 1_000_000.0


def make_spec(seed, corpus="a", model="m", fraction=1.0, external=(), baseline=None):
    return RunSpec(corpus, "en", model, "real", "ce", f"f{fraction}", seed, fraction, False, external, baseline, {})


def finish(root, spec, seconds, timestamp=NOW, corpus=None):
    path = run_directory(root, spec.identity(corpus))
    path.mkdir(parents=True)
    (path / "runtime.json").write_text(json.dumps({"total_seconds": seconds}))
    (path / "completed").write_text("completed\n")
    os.utime(path / "completed", (timestamp, timestamp))


def status_of(root, specs, name="demo"):
    cache = progress.RunCache()
    runs = [cache.get(root, spec) for spec in specs]
    estimator = progress.Estimator()
    for spec, run in zip(specs, runs):
        if run is not None:
            estimator.add(name, spec, run)
    return progress.build_status("demo", name, specs, runs, estimator, NOW)


def test_counts_and_remaining_time(tmp_path):
    specs = [make_spec(seed) for seed in range(4)]
    finish(tmp_path, specs[0], 100)
    finish(tmp_path, specs[1], 200)
    status = status_of(tmp_path, specs)
    assert (status.done, status.total, status.unknown) == (2, 4, 0)
    assert status.elapsed == pytest.approx(300)
    assert status.remaining == pytest.approx(300)
    assert status.active


def test_time_of_the_current_run_is_discounted(tmp_path):
    specs = [make_spec(seed) for seed in range(2)]
    finish(tmp_path, specs[0], 100, timestamp=NOW - 40)
    assert status_of(tmp_path, specs).remaining == pytest.approx(60)


def test_old_progress_is_reported_as_paused(tmp_path):
    specs = [make_spec(seed) for seed in range(2)]
    finish(tmp_path, specs[0], 100, timestamp=NOW - 5000)
    status = status_of(tmp_path, specs)
    assert not status.active
    assert "paused" in progress.describe(status, NOW)


def test_reduced_data_uses_scaled_estimates(tmp_path):
    specs = [make_spec(1), make_spec(1, fraction=0.25)]
    finish(tmp_path, specs[0], 100)
    assert status_of(tmp_path, specs).remaining == pytest.approx(25)


def test_missing_estimates_are_counted(tmp_path):
    specs = [make_spec(1), make_spec(1, corpus="b")]
    finish(tmp_path, specs[0], 100)
    assert status_of(tmp_path, specs).unknown == 1


def test_official_run_needs_every_external_result(tmp_path):
    root = tmp_path / "runs"
    spec = make_spec(1, external=(("b", "en"),))
    finish(root, spec, 100)
    assert progress.RunCache().get(root, spec) is None
    finish(root, spec, 100, corpus="b")
    assert progress.RunCache().get(root, spec).seconds == 100


def test_meter_shows_counts():
    status = progress.Status("demo", 3, 4, 0, 0, 0, False)
    line = progress.meter(status, 100)
    assert "75%" in line
    assert "3/4" in line


def test_blocks_separate_reduced_data_and_name_baselines():
    assert progress.block_name(make_spec(1, model="tfidf_ensemble", baseline="tfidf_ensemble")) == "a tfidf_ensemble"
    assert progress.block_name(make_spec(1, fraction=0.5)) == "a m (reduced)"

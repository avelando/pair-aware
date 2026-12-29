import fcntl
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from datetime import UTC, datetime
from pathlib import Path

import progress
import pytest

NOW = 1_000_000.0


def stamp(value):
    return datetime.fromtimestamp(value, UTC).isoformat()


def identity(seed, corpus="a", model="m", configuration="full"):
    return {
        "corpus": corpus,
        "model": model,
        "strategy": "real",
        "loss": "ce",
        "seed": seed,
        "configuration": configuration,
    }


def runs(model="m"):
    return [
        {**identity(seed, model=model, configuration=configuration), "fraction": fraction}
        for configuration, fraction in (("full", 1.0), ("fraction_025", 0.25))
        for seed in (1, 2)
    ]


def plan(path, model="m"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "plan.json").write_text(json.dumps({"campaign_id": "x", "runs": runs(model)}))


def state(root, key="demo-gpu", **updates):
    path = root / "artifacts/campaigns" / key
    path.mkdir(parents=True, exist_ok=True)
    data = {
        "campaign": key.rsplit("-", 1)[0],
        "config": "configs/demo.yaml",
        "total": 4,
        "status": "running",
        "mode": "exploratory",
        "started_utc": stamp(NOW - 500),
        "updated_utc": stamp(NOW - 2),
        "done": 1,
        "skipped": 0,
        "failed": 0,
        "run_seconds": {"a/m/full": [100]},
        "current": {
            "identity": identity(2),
            "started_utc": stamp(NOW - 40),
            "phase": "train",
            "step": 3,
            "steps": 10,
            "epoch": 1,
            "epochs": 2,
        },
    }
    if not (path / "plan.json").exists():
        plan(path, "m" if key.endswith("-gpu") else "cpu")
    temporary = path / "temporary.json"
    temporary.write_text(json.dumps({**data, **updates}))
    temporary.replace(path / "state.json")
    return path


def event(path, seed=1, seconds=100, name="run_finished", at=NOW - 50):
    with (path / "events.jsonl").open("a") as handle:
        data = {"event": name, "time_utc": stamp(at), "seconds": seconds, "identity": identity(seed)}
        print(json.dumps(data), file=handle)


def image(root, details=False, inventory=None):
    rows = progress.snapshot(root, inventory, NOW, details)
    return "\n".join(progress.Display(sys.stdout).format(i, row, 160) for i, row in enumerate(rows))


def test_counts_blocks_and_estimated_end(tmp_path):
    path = state(tmp_path)
    event(path)
    lines = image(tmp_path).splitlines()
    assert "GPU demo-gpu running  heartbeat 2s" in lines[0]
    assert "1/4" in lines[1]
    assert "elapsed 0:08:20 left 0:01:50 end" in lines[1]
    assert "3/10" in lines[2]
    assert "train epoch 1/2 a m real ce 1 seed=2" in lines[2]
    assert "a m full 1/2" in lines[3] and "left 0:01:00" in lines[3]
    assert "a m reduced 0/2" in lines[4] and "left 0:00:50" in lines[4]


def test_estimator_prefers_same_fraction_and_never_guesses():
    estimator = progress.Estimator()
    estimator.add("a", "m", 1.0, 100)
    estimator.add("a", "m", 0.25, 40)
    estimator.add("other", "m", 1, 900)
    full = progress.run_from(identity(1))
    reduced = progress.run_from(identity(2, configuration="fraction_025"))
    half = progress.run_from(identity(3, configuration="fraction_050"))
    other_model = progress.run_from(identity(1, model="other"))
    assert estimator.seconds(full) == 100
    assert estimator.seconds(reduced) == 40
    assert estimator.seconds(half) == pytest.approx(65)
    assert estimator.seconds(other_model) is None
    assert progress.estimate([full, other_model], 2, estimator) is None
    assert progress.estimate([full], 2, estimator) is None


def test_silent_lost_finished_and_concurrent_devices(tmp_path):
    gpu = state(tmp_path, updated_utc=stamp(NOW - 61))
    event(gpu)
    state(tmp_path, "demo-cpu", done=4, status="finished", finished_utc=stamp(NOW), current=None, failed=1)
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"containers": {"demo-gpu": "running"}}))
    text = image(tmp_path, inventory=inventory)
    assert "GPU demo-gpu silent  heartbeat 61s" in text
    assert "demo-cpu finished FAILED=1 4/4" in text
    assert text.count("demo-cpu") == 1
    assert "demo-cpu a cpu full 2/2" in image(tmp_path, details=True, inventory=inventory)
    state(tmp_path, "demo-cpu", done=0, failed=0, current=None)
    inventory.write_text(json.dumps({"containers": {"demo-cpu": "running"}}))
    text = image(tmp_path, inventory=inventory)
    assert "demo-gpu lost 1/4" in text
    assert "demo-cpu running 0/4" in text


def test_partially_written_files_and_frozen_pending_official_plan(tmp_path, capsys):
    path = state(tmp_path, current=None)
    (path / "state.json").write_text('{"incomplete":')
    (path / "events.jsonl").write_text('{"event":')
    (path / "plan.json").write_text('{"runs": [')
    fits = [{"nominal_fraction": run["fraction"], "evaluations": [{"identity": run}]} for run in runs()]
    formal = tmp_path / "configs/official.manifest.json"
    formal.parent.mkdir()
    formal.write_text(json.dumps({"fits": fits}))
    assert progress.main(["--once"], root=tmp_path) == 0
    output = capsys.readouterr().out
    assert "Official frozen plan 4 runs  estimate unknown" in output
    assert "\x1b" not in output


def read_until(fd, needle, timeout=3):
    result = b""
    limit = time.monotonic() + timeout
    while needle not in result and time.monotonic() < limit:
        ready, _, _ = select.select([fd], [], [], max(0, limit - time.monotonic()))
        if ready:
            result += os.read(fd, 65536)
    assert needle in result, result.decode(errors="replace")
    return result


def winsize(fd, rows, cols):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def test_live_bars_redraw_in_pty_and_resize(tmp_path):
    path = state(tmp_path)
    event(path)
    master, slave = pty.openpty()
    winsize(slave, 24, 150)
    env = {**os.environ, "PYTHONPATH": str(Path(progress.__file__).parent)}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; import progress; "
            "sys.exit(progress.main(['--interval', '0.05'], root=Path(sys.argv[1])))",
            str(tmp_path),
        ],
        stdout=slave,
        stderr=slave,
        env=env,
    )
    try:
        first = read_until(master, b"demo-gpu a m reduced")
        assert b"3/10" in first and b"|\xe2\x96\x88" in first
        initial = json.loads((path / "state.json").read_text())
        updated = {**initial["current"], "step": 8, "phase": "validation", "epoch": 2}
        state(tmp_path, current=updated)
        moving = read_until(master, b"validation epoch 2/2")
        assert b"8/10" in moving
        assert b"\x1b[H" in moving and b"\x1b[2J" not in moving
        winsize(slave, 4, 96)
        compacted = read_until(master, b"3 rows hidden")
        assert b"\x1b[K" in compacted
        winsize(slave, 24, 150)
        state(tmp_path, status="finished", done=4, current=None)
        finished = read_until(master, b"demo-gpu finished 4/4")
        assert b"\x1b[2J" not in finished
        proc.send_signal(signal.SIGINT)
        read_until(master, b"\x1b[?25h")
        assert proc.wait(timeout=3) == 0
        assert json.loads((path / "state.json").read_text())["status"] == "finished"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        os.close(master)
        os.close(slave)


def test_frozen_plan_is_estimated_from_measured_runs(tmp_path):
    path = state(tmp_path)
    event(path)
    fits = [{"nominal_fraction": run["fraction"], "evaluations": [{"identity": run}]} for run in runs()]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/official.manifest.json").write_text(json.dumps({"fits": fits}))
    assert "Official frozen plan 4 runs  estimate 0:04:10" in image(tmp_path)


def test_estimates_of_a_campaign_ignore_the_times_of_others(tmp_path):
    state(tmp_path, "pilot-gpu", done=4, status="finished", finished_utc=stamp(NOW), run_seconds={"a/m/full": [1]})
    state(tmp_path, done=0, run_seconds={}, current=None)
    line = next(line for line in image(tmp_path).splitlines() if line.startswith("demo-gpu"))
    assert "left unknown" in line

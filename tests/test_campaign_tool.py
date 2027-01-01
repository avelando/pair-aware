import json
import os
import sys
from datetime import UTC, datetime, timedelta

import campaign
import pytest

FAKE = """
import json, os, sys
from pathlib import Path

storage = Path(os.environ["FAKE_STATE"])
items = json.loads(storage.read_text())
args = sys.argv[1:]
with Path(os.environ["FAKE_CALLS"]).open("a") as handle:
    print(json.dumps(args), file=handle)
action = args[0]
if action == "ps":
    print(json.dumps(items))
elif action == "container":
    sys.exit(0 if any(args[-1] in item["Names"] for item in items) else 1)
elif action == "image":
    sys.exit(0 if os.environ.get("FAKE_IMAGE", "yes") == "yes" else 1)
elif action == "run":
    if "--name" not in args:
        sys.exit(0)
    name = args[args.index("--name") + 1]
    if any(name in item["Names"] for item in items):
        sys.exit(125)
    labels = dict(args[index + 1].split("=", 1) for index, value in enumerate(args) if value == "--label")
    items.append({"Id": "fake-" + name, "Names": [name], "State": "running", "Labels": labels})
    print(items[-1]["Id"])
elif action == "stop":
    next(item for item in items if item["Id"] == args[-1])["State"] = "exited"
elif action == "logs":
    if os.environ.get("FAKE_LOGS_FAIL"):
        sys.exit(125)
    print("log from " + args[-1])
    print("runner stderr", file=sys.stderr)
elif action == "rm":
    items = [item for item in items if item["Id"] != args[-1]]
else:
    sys.exit(2)
storage.write_text(json.dumps(items))
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    podman = bin_dir / "podman"
    podman.write_text(f"#!{sys.executable}\n{FAKE}")
    podman.chmod(0o755)
    for name, script in {
        "systemd-run": """
printf '%s\n' "$*" >> "$FAKE_SERVICE_CALLS"
while [ "$1" != podman ]; do shift; done
exec "$@"
""",
        "nvidia-smi": 'printf "%s" "${FAKE_GPU_PIDS-}"',
        "git": """
printf '%s\n' "$*" >> "$FAKE_GIT_CALLS"
case "$*" in
  "branch --show-current") echo "${FAKE_BRANCH-main}" ;;
  "rev-parse HEAD") echo abc ;;
  "rev-parse origin/main") echo "${FAKE_REMOTE-abc}" ;;
esac
""",
    }.items():
        tool = bin_dir / name
        tool.write_text(f"#!/bin/sh\n{script}\n")
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("FAKE_STATE", str(tmp_path / "podman.json"))
    monkeypatch.setenv("FAKE_CALLS", str(tmp_path / "calls.jsonl"))
    monkeypatch.setenv("FAKE_GIT_CALLS", str(tmp_path / "git.txt"))
    monkeypatch.setenv("FAKE_SERVICE_CALLS", str(tmp_path / "service.txt"))
    (tmp_path / "podman.json").write_text("[]")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/config.yaml").write_text('name: "demo" # a campaign\n')
    monkeypatch.setattr(campaign, "account_memory", lambda: 32 * campaign.GIB)
    return tmp_path


def manager(project, *args):
    return campaign.main(list(args), root=project)


def start(project, device="cpu", mode="exploratory"):
    return manager(project, "start", "--config", "configs/config.yaml", "--mode", mode, "--device", device)


def calls(project, command):
    return [
        values
        for line in (project / "calls.jsonl").read_text().splitlines()
        if (values := json.loads(line))[0] == command
    ]


def options(args, option):
    return [args[index + 1] for index, arg in enumerate(args) if arg == option]


def state(project, device, **updates):
    path = project / "artifacts/campaigns" / f"demo-{device}"
    path.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    data = {
        "campaign": "demo",
        "device": device,
        "mode": "exploratory",
        "config": "configs/config.yaml",
        "status": "running",
        "started_utc": now.isoformat(),
        "updated_utc": now.isoformat(),
        "total": 12,
        "done": 4,
        "skipped": 2,
        "failed": 1,
        "current": {"identity": {"corpus": "demo-corpus", "model": "model", "seed": 42}},
    }
    (path / "state.json").write_text(json.dumps({**data, **updates}))
    return path


def test_exploratory_launch_only_mounts_development_and_detaches(project):
    assert start(project, "gpu") == 0
    args = calls(project, "run")[0]
    assert "-d" in args and "--rm" not in args and "--publish" not in args
    service = (project / "service.txt").read_text()
    assert service.startswith("--user --wait ") and "--scope" not in service
    assert "--property=KillMode=process" in service and "--unit=pair-aware-demo-gpu-" in service
    assert " -- podman run -d " in service
    assert options(args, "--name") == ["pair-aware-demo-gpu"]
    assert options(args, "--label") == ["project=pair-aware", "campaign=demo", "device=gpu", "mode=exploratory"]
    assert options(args, "--memory") == ["14g"]
    assert options(args, "--cpus") == ["7"]
    assert options(args, "--device") == ["nvidia.com/gpu=0", "gpu"]
    assert options(args, "--stop-signal") == ["SIGTERM"]
    assert "HF_HUB_OFFLINE=1" in options(args, "--env")
    mounts = {value.split(":", 1)[1] for value in options(args, "--volume")}
    assert mounts == {
        "/workspace/artifacts:rw",
        *{
            f"/workspace/{path}:ro"
            for path in (
                "src",
                "configs",
                "tools",
                "tests",
                "pyproject.toml",
                "uv.lock",
                "containers",
                ".git",
                ".cache",
                "data/development",
                "data/manifests",
            )
        },
    }
    assert args[-10:] == [
        "localhost/pair-aware:1.1.0",
        "python",
        "-m",
        "pair_aware.experiments.run",
        "--config",
        "configs/config.yaml",
        "--mode",
        "exploratory",
        "--device",
        "gpu",
    ]
    assert start(project) == 0
    assert "--device" not in calls(project, "run")[1][:-6]
    assert options(calls(project, "run")[1], "--memory") == ["10g"]
    assert start(project, "gpu") == 1
    assert len(calls(project, "run")) == 2


def test_official_fetch_and_isolation(project, monkeypatch):
    monkeypatch.setenv("FAKE_REMOTE", "different")
    assert start(project, mode="official") == 1
    assert not calls(project, "run")
    git = (project / "git.txt").read_text().splitlines()
    assert git == ["fetch origin", "branch --show-current", "rev-parse HEAD", "rev-parse origin/main"]
    monkeypatch.setenv("FAKE_REMOTE", "abc")
    assert start(project, mode="official") == 0
    mounts = {value.split(":", 1)[1] for value in options(calls(project, "run")[0], "--volume")}
    assert mounts == {"/workspace:ro", "/workspace/artifacts:rw", "/workspace/results/official:rw"}
    assert options(calls(project, "run")[0], "--tmpfs") == ["/workspace/data/raw:ro,size=1m,notmpcopyup"]


def test_supplementary_campaigns_write_only_to_their_own_directory(project, monkeypatch):
    monkeypatch.setenv("FAKE_REMOTE", "different")
    assert start(project, mode="supplementary") == 1
    monkeypatch.setenv("FAKE_REMOTE", "abc")
    assert start(project, mode="supplementary") == 0
    mounts = {value.split(":", 1)[1] for value in options(calls(project, "run")[0], "--volume")}
    assert mounts == {"/workspace:ro", "/workspace/artifacts:rw", "/workspace/results/supplementary/demo:rw"}
    assert (project / "results/supplementary/demo").is_dir()
    assert not (project / "results/official").exists()


def test_preparation_runs_in_the_foreground_without_test_data(project, monkeypatch):
    assert manager(project, "prepare", "--config", "configs/config.yaml") == 0
    args = calls(project, "run")[0]
    assert "-d" not in args and "--rm" in args
    assert args[-3:] == ["pair_aware.experiments.prepare_pairs", "--config", "configs/config.yaml"]
    assert not any("data/evaluation" in value or "data/raw" in value for value in options(args, "--volume"))
    monkeypatch.setenv("FAKE_GPU_PIDS", "42")
    assert manager(project, "prepare", "--config", "configs/config.yaml") == 1


def test_preflight_rejects_missing_image_gpu_process_memory_and_disk(project, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_IMAGE", "no")
    assert start(project) == 1
    assert "podman image" in capsys.readouterr().err
    monkeypatch.setenv("FAKE_IMAGE", "yes")
    monkeypatch.setenv("FAKE_GPU_PIDS", "42\n93")
    assert start(project, "gpu") == 1
    assert "42, 93" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(campaign, "account_memory", lambda: 9 * campaign.GIB)
        assert start(project) == 1
        assert "available account memory" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(campaign.shutil, "disk_usage", lambda _: type("Disk", (), {"free": 9 * campaign.GIB})())
        assert start(project) == 1
        assert "free disk" in capsys.readouterr().err
    assert not calls(project, "run")


def test_lifecycle_logs_and_resume_after_reboot(project, capsys):
    assert start(project, "gpu") == 0
    capsys.readouterr()
    now = datetime.now(UTC)
    gpu = state(project, "gpu", updated_utc=(now - timedelta(seconds=70)).isoformat())
    state(project, "cpu")
    assert manager(project, "status") == 0
    status = capsys.readouterr().out
    assert "demo-cpu lost container=gone" in status
    assert "demo-gpu silent container=running heartbeat=" in status
    assert "planned=12 done=4 skipped=2 failed=1" in status
    assert "current=demo-corpus/model/42" in status
    assert manager(project, "pause", "demo", "--device", "gpu") == 0
    assert (gpu / "control").read_text() == "drain\n"
    fake = project / "podman.json"
    items = json.loads(fake.read_text())
    items[0]["State"] = "exited"
    fake.write_text(json.dumps(items))
    state(project, "gpu", status="drained")
    assert manager(project, "status", "demo-gpu") == 0
    assert "demo-gpu drained container=exited" in capsys.readouterr().out
    logs = list((project / "artifacts/logs").glob("demo-gpu-*.txt"))
    assert len(logs) == 1
    assert set(logs[0].read_text().splitlines()) == {"runner stderr", "log from fake-pair-aware-demo-gpu"}
    assert json.loads(fake.read_text()) == []
    assert manager(project, "logs", "demo-gpu") == 0
    assert "runner stderr" in capsys.readouterr().out
    assert manager(project, "resume", "demo-gpu") == 0
    assert not (gpu / "control").exists()
    assert calls(project, "run")[0] == calls(project, "run")[1]
    assert manager(project, "stop", "demo-gpu") == 0
    assert calls(project, "stop") == [["stop", "--time", "120", "fake-pair-aware-demo-gpu"]]
    assert len(list((project / "artifacts/logs").glob("demo-gpu-*.txt"))) == 2


def test_never_stops_or_collects_a_foreign_container(project):
    path = project / "podman.json"
    foreign = {"Id": "foreign", "Names": ["pair-aware-demo-cpu"], "State": "running", "Labels": {"project": "other"}}
    path.write_text(json.dumps([foreign]))
    state(project, "cpu")
    assert manager(project, "stop", "demo-cpu") == 1
    assert start(project) == 1
    assert not calls(project, "stop")
    assert not calls(project, "rm")
    assert json.loads(path.read_text()) == [foreign]


def test_failures_pending_and_follow(project, capsys):
    assert start(project) == 0
    path = state(project, "cpu")
    event = {"event": "run_failed", "identity": {"corpus": "demo-corpus", "seed": 1}, "message": "CUDA error"}
    (path / "events.jsonl").write_text(json.dumps(event) + '\n{"event":')
    capsys.readouterr()
    assert manager(project, "failures") == 0
    assert manager(project, "pending") == 0
    assert "demo-cpu failed=1\n  " in (output := capsys.readouterr().out)
    assert "demo-corpus/1 CUDA error" in output
    assert "demo-cpu pending=6/12" in output
    assert manager(project, "logs", "demo-cpu", "--follow") == 0
    assert calls(project, "logs") == [["logs", "--follow", "fake-pair-aware-demo-cpu"]]


def memory_files(root, ceiling):
    user_slice = root / f"user.slice/user-{os.getuid()}.slice"
    user_slice.mkdir(parents=True)
    (user_slice / "memory.max").write_text(f"{ceiling}\n")
    (user_slice / "memory.stat").write_text(f"anon {3 * campaign.GIB}\nfile {11 * campaign.GIB}\n")
    (root / "meminfo").write_text("MemTotal: 1 kB\nMemAvailable: 41943040 kB\n")
    return root, root / "meminfo"


def test_account_memory_uses_only_anonymous_usage(tmp_path):
    assert campaign.account_memory(*memory_files(tmp_path, 32 * campaign.GIB)) == 29 * campaign.GIB


def test_memory_never_exceeds_what_the_machine_has_available(tmp_path):
    assert campaign.account_memory(*memory_files(tmp_path / "large", 64 * campaign.GIB)) == 40 * campaign.GIB
    assert campaign.account_memory(*memory_files(tmp_path / "none", "max")) == 40 * campaign.GIB
    assert campaign.account_memory(tmp_path / "absent", tmp_path / "none" / "meminfo") == 40 * campaign.GIB


def test_gpu_name_can_be_changed_and_unsupported_process_queries_are_ignored(project, monkeypatch):
    monkeypatch.setenv("FAKE_GPU_PIDS", "[N/A]\n")
    monkeypatch.setenv("PAIR_AWARE_GPU", "nvidia.com/gpu=all")
    assert start(project, device="gpu") == 0
    assert options(calls(project, "run")[0], "--device")[0] == "nvidia.com/gpu=all"


def test_container_is_retained_when_logs_cannot_be_saved(project, monkeypatch):
    assert start(project) == 0
    monkeypatch.setenv("FAKE_LOGS_FAIL", "1")
    assert manager(project, "stop", "demo-cpu") == 1
    assert not calls(project, "rm")
    assert json.loads((project / "podman.json").read_text())[0]["State"] == "exited"
    assert not list((project / "artifacts/logs").glob("*.txt"))
    monkeypatch.delenv("FAKE_LOGS_FAIL")
    assert manager(project, "status") == 0
    assert calls(project, "rm") == [["rm", "fake-pair-aware-demo-cpu"]]
    assert len(list((project / "artifacts/logs").glob("*.txt"))) == 1

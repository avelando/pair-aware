import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "localhost/pair-aware:1.1.0"
DEFAULT_GPU = "nvidia.com/gpu=0"
PROJECT_LABEL = "project=pair-aware"
MEMORY = {"cpu": 10, "gpu": 14}
THREADS = 7
GIB = 1024**3
UTC = timezone(timedelta(0))
MIN_FREE_DISK = 10 * GIB
ALIVE = {"running", "paused", "stopping", "restarting", "created", "initialized"}
READONLY = (
    "src",
    "configs",
    "tools",
    "tests",
    "pyproject.toml",
    "uv.lock",
    "containers",
    ".git",
    "data/development",
    "data/manifests",
    ".cache",
)
FROZEN_MODES = ("official", "supplementary")
NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
NAME_LINE = re.compile(rf"""^name:[ \t]+(?:'({NAME})'|"({NAME})"|({NAME}))(?:(?:[ \t]+\#.*)|[ \t]*)$""", re.M)


class CampaignError(Exception):
    pass


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_events(path: Path) -> Iterator[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event
    except OSError:
        return


def atomic_text(path: Path, content: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def command(*args: str, cwd: Path | None = None, timeout: float = 30) -> str:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise CampaignError(f"{' '.join(args[:2])}: {detail}")
    return result.stdout.strip()


@dataclass(frozen=True)
class Container:
    id: str
    name: str
    state: str
    labels: dict[str, str]

    @property
    def alive(self) -> bool:
        return self.state in ALIVE


def container_name(key: str) -> str:
    return f"pair-aware-{key}"


def containers() -> dict[str, Container]:
    if not shutil.which("podman"):
        raise CampaignError("Podman is not on PATH")
    items = json.loads(command("podman", "ps", "-a", "--filter", f"label={PROJECT_LABEL}", "--format", "json"))
    found = {}
    for item in items or []:
        labels = item.get("Labels") or {}
        names = item.get("Names") or []
        campaign, device = labels.get("campaign", ""), labels.get("device")
        if labels.get("project") != "pair-aware" or not re.fullmatch(NAME, campaign) or device not in MEMORY:
            continue
        key = f"{campaign}-{device}"
        if labels.get("mode") in {*FROZEN_MODES, "exploratory"} and container_name(key) in names:
            found[key] = Container(item["Id"], container_name(key), item["State"].lower(), labels)
    return found


def campaign_dirs(root: Path) -> dict[str, Path]:
    return {
        path.name: path
        for path in (root / "artifacts/campaigns").glob("*")
        if path.is_dir() and re.fullmatch(rf"{NAME}-(gpu|cpu)", path.name)
    }


def timestamp(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def state_token(state: dict[str, Any]) -> list[Any]:
    return [state.get(key) for key in ("campaign_id", "started_utc", "updated_utc")]


def state_for(path: Path) -> dict[str, Any]:
    launch = read_json(path / "launch.json")
    state = read_json(path / "state.json")
    if launch and (not state or state_token(state) == launch.get("previous_state")):
        return launch
    return state


def lifecycle(state: dict[str, Any], container: str | None, now: float) -> tuple[str, float | None]:
    heartbeat = timestamp(state.get("updated_utc"))
    age = None if heartbeat is None else max(0.0, now - heartbeat)
    status = state.get("status")
    if status in ("running", "starting"):
        if container is not None and container not in ALIVE:
            return "lost", age
        if container in ALIVE and age is not None and age > 60:
            return "silent", age
    return status or ("starting" if container in ALIVE else "unknown"), age


def run_identity(value: Any) -> str:
    if isinstance(value, dict):
        fields = ("corpus", "model", "strategy", "loss", "configuration", "seed")
        return "/".join(str(value[field]) for field in fields if field in value)
    return str(value) if value else "-"


def number(value: Any) -> int:
    return max(0, value) if type(value) is int else 0


def failure_events(path: Path) -> Iterator[dict[str, Any]]:
    return (event for event in read_events(path / "events.jsonl") if "fail" in str(event.get("event", "")).lower())


def archive(root: Path, key: str, container: Container) -> Path:
    log_dir = root / "artifacts/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    target = log_dir / f"{key}-{stamp}.txt"
    with NamedTemporaryFile(dir=log_dir, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            subprocess.run(
                ["podman", "logs", container.id],
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    command("podman", "rm", container.id)
    return target


def saved_logs(root: Path, key: str) -> list[Path]:
    return sorted((root / "artifacts/logs").glob(f"{key}-*.txt"))


@contextmanager
def locked(root: Path) -> Iterator[None]:
    base = root / "artifacts"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "campaign-manager.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def gpu_device() -> list[str]:
    return ["--device", os.environ.get("PAIR_AWARE_GPU") or DEFAULT_GPU]


def machine_memory(meminfo: Path) -> int:
    rows = meminfo.read_text(encoding="utf-8").splitlines()
    return next(int(row.split()[1]) * 1024 for row in rows if row.startswith("MemAvailable:"))


def account_memory(cgroups: Path = Path("/sys/fs/cgroup"), meminfo: Path = Path("/proc/meminfo")) -> int:
    user_slice = cgroups / f"user.slice/user-{os.getuid()}.slice"
    try:
        ceiling = (user_slice / "memory.max").read_text().strip()
    except FileNotFoundError:
        ceiling = "max"
    if ceiling == "max":
        return machine_memory(meminfo)
    stats = dict(line.split() for line in (user_slice / "memory.stat").read_text().splitlines())
    return min(int(ceiling) - int(stats["anon"]), machine_memory(meminfo))


def results_path(mode: str, name: str) -> str:
    return "results/official" if mode == "official" else f"results/supplementary/{name}"


def preflight(root: Path, key: str, mode: str, device: str, found: dict[str, Container]) -> None:
    command("podman", "image", "exists", IMAGE)
    if key in found and found[key].alive:
        raise CampaignError(f"{container_name(key)} already exists in state {found[key].state}")
    if key not in found:
        name = container_name(key)
        check = subprocess.run(
            ["podman", "container", "exists", name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if check.returncode == 0:
            raise CampaignError(f"The name {name} is used by an unmanaged container")
        if check.returncode != 1:
            raise CampaignError(f"Cannot check container name {name}: {check.stderr.strip()}")
    active = [item for item in found.values() if item.alive]
    if (len(active) + 1) * THREADS > 16:
        raise CampaignError("The project CPU budget is already allocated")
    if account_memory() < MEMORY[device] * GIB:
        raise CampaignError(f"Need {MEMORY[device]} GiB of available account memory")
    storage = ["artifacts"] if mode == "exploratory" else ["artifacts", results_path(mode, key.rsplit("-", 1)[0])]
    for path in storage:
        location = root / path
        filesystem = next(candidate for candidate in (location, *location.parents) if candidate.is_dir())
        if shutil.disk_usage(filesystem).free < MIN_FREE_DISK:
            raise CampaignError(f"Need at least 10 GiB of free disk space for {path}")
    if device == "gpu":
        if any(item.labels["device"] == "gpu" for item in active):
            raise CampaignError("A project GPU campaign already holds the GPU")
        pids = command(
            "nvidia-smi",
            "--id=0",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        )
        active_pids = [line.strip() for line in pids.splitlines() if line.strip().isdigit()]
        if active_pids:
            raise CampaignError(f"GPU has existing compute processes: {', '.join(active_pids)}")
    if mode in FROZEN_MODES:
        command("git", "fetch", "origin", cwd=root, timeout=120)
        if command("git", "branch", "--show-current", cwd=root) != "main" or command(
            "git",
            "rev-parse",
            "HEAD",
            cwd=root,
        ) != command("git", "rev-parse", "origin/main", cwd=root):
            raise CampaignError(f"{mode.capitalize()} mode requires main at the fetched origin/main")


def config_metadata(root: Path, value: str) -> tuple[Path, str]:
    path = (root / value).resolve()
    if not path.is_relative_to(root / "configs") or path.suffix not in (".yaml", ".yml"):
        raise CampaignError("The config must be a YAML file inside configs/")
    names = NAME_LINE.findall(path.read_text(encoding="utf-8-sig"))
    if len(names) != 1:
        raise CampaignError("The campaign config needs one top-level 'name: campaign' scalar")
    return path.relative_to(root), next(filter(None, names[0]))


def mounts(root: Path, mode: str, name: str) -> list[str]:
    writable = ["artifacts"]
    if mode in FROZEN_MODES:
        writable.append(results_path(mode, name))
        args = ["--volume", f"{root}:/workspace:ro", "--tmpfs", "/workspace/data/raw:ro,size=1m,notmpcopyup"]
    else:
        args = [part for path in READONLY for part in ("--volume", f"{root / path}:/workspace/{path}:ro")]
    for path in writable:
        args += ["--volume", f"{root / path}:/workspace/{path}:rw"]
    return args


def environment() -> list[str]:
    values = {
        "HF_HOME": "/workspace/.cache/huggingface",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "GIT_OPTIONAL_LOCKS": "0",
    }
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    values |= dict.fromkeys(names, str(THREADS))
    return [part for name, value in values.items() for part in ("--env", f"{name}={value}")]


def prepare(root: Path, value: str, found: dict[str, Container]) -> None:
    config, name = config_metadata(root, value)
    key = f"{name}-gpu"
    preflight(root, key, "exploratory", "gpu", found)
    limits = ["--memory", f"{MEMORY['gpu']}g", "--cpus", str(THREADS), "--network", "none", "--workdir", "/workspace"]
    module = ["python", "-m", "pair_aware.experiments.prepare_pairs", "--config", config.as_posix()]
    labels = ["--label", PROJECT_LABEL, "--label", "purpose=preparation"]
    args = ["podman", "run", "--rm", *labels, *limits, *mounts(root, "exploratory", name), *environment()]
    subprocess.run([*args, *gpu_device(), IMAGE, *module], check=True)


def own_service(key: str) -> list[str]:
    if not shutil.which("systemd-run"):
        raise CampaignError("systemd-run is required to detach a campaign from the terminal")
    unit = f"{container_name(key)}-{os.getpid()}"
    options = ["--wait", "--pipe", "--quiet", "--collect", "--slice=app.slice", "--property=KillMode=process"]
    return ["systemd-run", "--user", *options, f"--unit={unit}", "--"]


def launch_arguments(root: Path, config: Path, name: str, mode: str, device: str) -> list[str]:
    key = f"{name}-{device}"
    args = [
        "podman",
        "run",
        "-d",
        "--name",
        container_name(key),
        "--label",
        PROJECT_LABEL,
        "--label",
        f"campaign={name}",
        "--label",
        f"device={device}",
        "--label",
        f"mode={mode}",
        "--stop-signal",
        "SIGTERM",
        "--memory",
        f"{MEMORY[device]}g",
        "--cpus",
        str(THREADS),
        "--network",
        "none",
        "--workdir",
        "/workspace",
    ]
    args += mounts(root, mode, name)
    args += environment()
    if device == "gpu":
        args += gpu_device()
    return args + [
        IMAGE,
        "python",
        "-m",
        "pair_aware.experiments.run",
        "--config",
        config.as_posix(),
        "--mode",
        mode,
        "--device",
        device,
    ]


def start(
    root: Path,
    value: str,
    mode: str,
    device: str,
    found: dict[str, Container],
    expected: str | None = None,
) -> None:
    config, name = config_metadata(root, value)
    key = f"{name}-{device}"
    if expected is not None and expected != key:
        raise CampaignError(f"The recorded config now names {key}, expected {expected}")
    preflight(root, key, mode, device, found)
    if mode in FROZEN_MODES:
        (root / results_path(mode, name)).mkdir(parents=True, exist_ok=True)
    if key in found:
        archive(root, key, found[key])
    path = root / "artifacts/campaigns" / key
    path.mkdir(parents=True, exist_ok=True)
    (path / "control").unlink(missing_ok=True)
    launch = {
        "campaign": name,
        "device": device,
        "mode": mode,
        "config": config.as_posix(),
        "container": container_name(key),
        "status": "starting",
        "started_utc": utc_now(),
        "previous_state": state_token(read_json(path / "state.json")),
    }
    identity = command(*own_service(key), *launch_arguments(root, config, name, mode, device), timeout=120)
    atomic_text(path / "launch.json", json.dumps(launch))
    print(f"Started {key} ({identity})")


def selected(target: str | None, keys: set[str], device: str | None = None) -> list[str]:
    matches = [
        key
        for key in sorted(keys)
        if (target is None or key == target or key.rsplit("-", 1)[0] == target)
        and (device is None or key.endswith(f"-{device}"))
    ]
    if target is not None and not matches:
        raise CampaignError(f"Campaign not found: {target}")
    return matches


def status_line(key: str, state: dict[str, Any], container: str, now: float) -> str:
    status, age = lifecycle(state, container, now)
    age_text = "unknown" if age is None else f"{age:.0f}s"
    raw_current = state.get("current")
    current = raw_current if isinstance(raw_current, dict) else {}
    planned = state.get("total", "?")
    done, skipped, failed = (number(state.get(field)) for field in ("done", "skipped", "failed"))
    return (
        f"{key} {status} container={container} heartbeat={age_text} planned={planned} "
        f"done={done} skipped={skipped} failed={failed} current={run_identity(current.get('identity'))}"
        f"{' ' + str(state['message']) if state.get('message') else ''}"
    )


def show_pending(key: str, state: dict[str, Any]) -> None:
    total = state.get("total")
    if type(total) is not int:
        print(f"{key} pending=unknown")
        return
    left = max(0, total - number(state.get("done")) - number(state.get("skipped")))
    print(f"{key} pending={left}/{total}")


def show_failures(key: str, state: dict[str, Any], path: Path) -> None:
    print(f"{key} failed={number(state.get('failed'))}")
    if state.get("message"):
        print(f"  {state['message']}")
    for event in failure_events(path):
        print(f"  {event.get('time_utc', '')} {run_identity(event.get('identity'))} {event.get('message', '')}")


def show_logs(root: Path, key: str, follow: bool) -> None:
    with locked(root):
        container = containers().get(key)
        if container and not container.alive:
            archive(root, key, container)
            container = None
        if container is None:
            files = saved_logs(root, key)
            if not files:
                raise CampaignError(f"No logs for {key}")
            with files[-1].open("rb") as handle:
                shutil.copyfileobj(handle, sys.stdout.buffer)
            return
    args = ["podman", "logs", *(["--follow"] if follow else []), container.id]
    try:
        subprocess.run(args, check=True)
    finally:
        with locked(root):
            current = containers().get(key)
            if current and current.id == container.id and not current.alive:
                archive(root, key, current)


def manage(root: Path, options: argparse.Namespace) -> None:
    action = options.action
    if action == "inventory":
        print(json.dumps({key: item.state for key, item in containers().items()}))
        return
    if action in {"pending", "failures"}:
        paths = campaign_dirs(root)
        for key in selected(options.target, set(paths), options.device):
            path = paths[key]
            state = state_for(path)
            if action == "pending":
                show_pending(key, state)
            else:
                show_failures(key, state, path)
        return
    if action == "logs":
        log_keys = set(campaign_dirs(root)) | set(containers())
        for key in selected(options.target, log_keys, options.device):
            show_logs(root, key, options.follow)
        return
    with locked(root):
        found = containers()
        if action == "start":
            start(root, options.config, options.mode, options.device, found)
            return
        if action == "prepare":
            prepare(root, options.config, found)
            return
        paths = campaign_dirs(root)
        keys = selected(options.target, set(paths) | set(found), options.device)
        exited = []
        for key in keys:
            path = paths.get(key, root / "artifacts/campaigns" / key)
            state = state_for(path)
            container = found.get(key)
            if action == "status":
                print(status_line(key, state, container.state if container else "gone", datetime.now().timestamp()))
                if container and not container.alive:
                    exited.append((key, container))
            elif action == "resume":
                if not all(field in state for field in ("config", "mode", "device")):
                    raise CampaignError(f"No recorded configuration for {key}")
                start(root, state["config"], state["mode"], state["device"], found, expected=key)
                found = containers()
            elif action == "pause":
                if container is None or not container.alive:
                    raise CampaignError(f"No live project container for {key}")
                path.mkdir(parents=True, exist_ok=True)
                atomic_text(path / "control", "drain\n")
                print(f"Drain requested for {key}")
            elif action == "stop":
                if container is None:
                    raise CampaignError(f"No project container for {key}")
                if container.alive:
                    command("podman", "stop", "--time", "120", container.id, timeout=135)
                print(f"Stopped {key}, logs: {archive(root, key, container)}")
        for key, container in exited:
            archive(root, key, container)


def main(arguments: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description="Manage Pair-Aware campaigns")
    actions = parser.add_subparsers(dest="action", required=True)
    launch = actions.add_parser("start")
    launch.add_argument("--config", required=True)
    launch.add_argument("--mode", required=True, choices=("exploratory", *FROZEN_MODES))
    launch.add_argument("--device", required=True, choices=MEMORY)
    preparation = actions.add_parser("prepare", help="Encode training texts and build pair tables")
    preparation.add_argument("--config", required=True)
    actions.add_parser("inventory", help=argparse.SUPPRESS)
    for action in ("status", "pause", "resume", "stop", "logs", "failures", "pending"):
        target = actions.add_parser(action)
        target.add_argument("target", nargs="?" if action in {"status", "failures", "pending"} else None)
        target.add_argument("--device", choices=MEMORY)
        if action == "logs":
            target.add_argument("--follow", action="store_true")
    options = parser.parse_args(arguments)
    try:
        manage(root.resolve(), options)
    except (CampaignError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"campaign: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

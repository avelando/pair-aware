import fcntl
import json
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.execute import utc_now
from pair_aware.experiments.matrix import RunSpec
from pair_aware.results.atomic import ensure_directory, write_atomic
from pair_aware.results.writer import encode_json

HEARTBEAT_SECONDS = 5.0


def identity(spec: RunSpec) -> dict:
    fields = spec.identity()
    fields.pop("language")
    return {**fields, "fraction": spec.fraction}


@contextmanager
def campaign_lock(directory: Path) -> Iterator[None]:
    ensure_directory(directory)
    with (directory / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CampaignError(f"Campaign device is locked: {directory.name}") from error
        yield


class CampaignState:
    def __init__(
        self,
        directory: Path,
        campaign: str,
        device: str,
        mode: str,
        config: str,
        commit: str | None,
        specs: list[RunSpec],
    ) -> None:
        self.directory = directory
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.heartbeat, daemon=True)
        self.last_progress = 0.0
        now = utc_now()
        self.state: dict = {
            "campaign_id": uuid.uuid4().hex,
            "campaign": campaign,
            "device": device,
            "mode": mode,
            "config": config,
            "commit": commit,
            "container": socket.gethostname(),
            "status": "running",
            "started_utc": now,
            "updated_utc": now,
            "finished_utc": None,
            "total": len(specs),
            "done": 0,
            "skipped": 0,
            "failed": 0,
            "current": None,
            "run_seconds": {},
            "message": "",
        }
        write_atomic(
            directory / "plan.json",
            encode_json(
                {"campaign_id": self.state["campaign_id"], "runs": [identity(spec) for spec in specs]}
            ).encode(),
        )
        write_atomic(directory / "events.jsonl", b"")
        self.event("running")
        self.thread.start()

    def write(self) -> None:
        self.state["updated_utc"] = utc_now()
        write_atomic(self.directory / "state.json", encode_json(self.state).encode())

    def event(self, name: str, run: dict | None = None, seconds: float | None = None, message: str = "") -> None:
        event = {"time_utc": utc_now(), "event": name, "identity": run, "seconds": seconds, "message": message}
        path = self.directory / "events.jsonl"
        line = (json.dumps(event, sort_keys=True) + "\n").encode()
        write_atomic(path, path.read_bytes() + line)
        self.write()

    def heartbeat(self) -> None:
        while not self.stopped.wait(HEARTBEAT_SECONDS):
            with self.lock:
                self.write()

    def drain_requested(self) -> bool:
        path = self.directory / "control"
        try:
            return path.read_text(encoding="utf-8").strip() == "drain"
        except FileNotFoundError:
            return False

    def start(self, spec: RunSpec) -> None:
        with self.lock:
            self.last_progress = 0
            self.state["current"] = {
                "identity": identity(spec),
                "started_utc": utc_now(),
                "phase": "train",
                "epoch": 0,
                "epochs": spec.settings.get("epochs", 1),
                "step": 0,
                "steps": None,
            }
            self.write()

    def progress(self, update: dict) -> None:
        with self.lock:
            self.state["current"].update(update)
            now = time.monotonic()
            if now - self.last_progress >= 1.0:
                self.last_progress = now
                self.write()

    def result(self, spec: RunSpec, kind: str, seconds: float | None = None, message: str = "") -> None:
        with self.lock:
            self.state["current"] = None
            counter = {"run_finished": "done", "run_skipped": "skipped", "run_failed": "failed"}[kind]
            self.state[counter] += 1
            if seconds is not None and kind == "run_finished":
                key = f"{spec.corpus}/{spec.model}/{spec.configuration}"
                self.state["run_seconds"].setdefault(key, []).append(seconds)
            self.event(kind, identity(spec), seconds, message)

    def close(self, status: str, message: str = "") -> None:
        self.stopped.set()
        self.thread.join()
        with self.lock:
            self.state.update(status=status, message=message, current=None, finished_utc=utc_now())
            self.event(status, message=message)
        if status == "drained":
            (self.directory / "control").unlink(missing_ok=True)

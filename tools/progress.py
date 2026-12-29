import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from tqdm import tqdm

from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.preflight import lock_path
from pair_aware.experiments.project import Project, default_project
from pair_aware.results import run_directory

OFFICIAL = "official"
ACTIVE_FACTOR = 3
ACTIVE_MINIMUM_SECONDS = 600


@dataclass(frozen=True)
class Finished:
    seconds: float
    fraction: float
    timestamp: float


@dataclass(frozen=True)
class Campaign:
    name: str
    root: Path
    specs: list[RunSpec]
    frozen: bool


@dataclass(frozen=True)
class Status:
    label: str
    done: int
    total: int
    elapsed: float
    remaining: float
    unknown: int
    active: bool


def load_campaigns(project: Project) -> list[Campaign]:
    campaigns = []
    for path in sorted((project.root / "configs").glob("*.yaml")):
        if path.name == project.corpora_config.name:
            continue
        campaign = load_campaign(path, project.corpora_config)
        official = path.stem == OFFICIAL
        root = project.official_dir / "runs" if official else project.artifacts_dir / "exploratory" / campaign.name
        campaigns.append(Campaign(campaign.name, root, expand(campaign), not official or lock_path(path).is_file()))
    return sorted(campaigns, key=lambda item: item.name == OFFICIAL)


class RunCache:
    def __init__(self) -> None:
        self.known: dict[Path, Finished] = {}

    def get(self, root: Path, spec: RunSpec) -> Finished | None:
        targets = [(spec.corpus, spec.language)]
        if root.name == "runs":
            targets += list(spec.external)
        paths = [run_directory(root, spec.identity(*target)) for target in targets]
        if not all((path / "completed").is_file() for path in paths):
            return None
        marker = (paths[0] / "completed").stat().st_mtime
        cached = self.known.get(paths[0])
        if cached is None or cached.timestamp != marker:
            seconds = json.loads((paths[0] / "runtime.json").read_text(encoding="utf-8"))["total_seconds"]
            cached = Finished(seconds, spec.fraction, marker)
            self.known[paths[0]] = cached
        return cached


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class Estimator:
    def __init__(self) -> None:
        self.exact = defaultdict(list)
        self.shared = defaultdict(list)

    def add(self, campaign: str, spec: RunSpec, run: Finished) -> None:
        self.exact[campaign, spec.corpus, spec.model, spec.fraction].append(run.seconds)
        self.shared[spec.corpus, spec.model].append(run.seconds / run.fraction)

    def seconds(self, campaign: str, spec: RunSpec) -> float | None:
        own = mean(self.exact.get((campaign, spec.corpus, spec.model, spec.fraction), []))
        if own is not None:
            return own
        scaled = mean(self.shared.get((spec.corpus, spec.model), []))
        return None if scaled is None else scaled * spec.fraction


def is_active(latest: float, expected: float | None, now: float) -> bool:
    return now - latest < max(ACTIVE_MINIMUM_SECONDS, ACTIVE_FACTOR * (expected or 0))


def build_status(
    label: str, campaign: str, specs: list[RunSpec], runs: list[Finished | None], estimator: Estimator, now: float
) -> Status:
    finished = [run for run in runs if run is not None]
    pending = [spec for spec, run in zip(specs, runs) if run is None]
    estimates = [estimator.seconds(campaign, spec) for spec in pending]
    known = [value for value in estimates if value is not None]
    latest = max((run.timestamp for run in finished), default=0.0)
    active = bool(pending) and bool(finished) and is_active(latest, estimates[0], now)
    current = min(now - latest, estimates[0] or 0.0) if active else 0.0
    return Status(
        label=label,
        done=len(finished),
        total=len(specs),
        elapsed=sum(run.seconds for run in finished),
        remaining=max(0.0, sum(known) - current),
        unknown=len(estimates) - len(known),
        active=active,
    )


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


def finish_time(seconds: float, now: float) -> str:
    return (datetime.fromtimestamp(now) + timedelta(seconds=seconds)).strftime("%d/%m %H:%M")


def describe(status: Status, now: float) -> str:
    if status.done == status.total:
        return f"done, {duration(status.elapsed)} of compute"
    left = f"{status.total - status.done} left, ~{duration(status.remaining)}"
    if status.unknown:
        left += f" + {status.unknown} without estimate"
    if status.active:
        return f"{left}, ends ~{finish_time(status.remaining, now)}"
    return f"{left}, {'paused' if status.done else 'not started'}"


def meter(status: Status, width: int, indent: int = 0) -> str:
    label = f"{' ' * indent}{status.label}"
    return tqdm.format_meter(
        status.done,
        status.total,
        0,
        ncols=min(width, 78),
        bar_format=f"{label:<40}{{percentage:3.0f}}%|{{bar}}| {{n_fmt}}/{{total_fmt}}",
    )


def device(spec: RunSpec) -> str:
    return "GPU" if spec.is_transformer else "CPU"


def grouped(campaign: Campaign, runs: list[Finished | None], key) -> dict[str, tuple[list, list]]:
    groups: dict[str, tuple[list, list]] = {}
    for spec, run in zip(campaign.specs, runs):
        members = groups.setdefault(key(spec), ([], []))
        members[0].append(spec)
        members[1].append(run)
    return groups


def block_name(spec: RunSpec) -> str:
    scope = "" if spec.fraction == 1 else " (reduced)"
    return f"{spec.corpus} {spec.model}{scope}"


def campaign_lines(
    campaign: Campaign, runs: list, estimator: Estimator, now: float, width: int, details: bool
) -> list[str]:
    lines = []
    for name, (specs, results) in grouped(campaign, runs, device).items():
        status = build_status(f"{campaign.name} ({name})", campaign.name, specs, results, estimator, now)
        lines.append(f"{meter(status, width)}  {describe(status, now)}")
        if status.done == status.total and not details:
            continue
        part = Campaign(campaign.name, campaign.root, specs, campaign.frozen)
        for block, (members, partial) in grouped(part, results, block_name).items():
            detail = build_status(block, campaign.name, members, partial, estimator, now)
            left = f"~{duration(detail.remaining)}" if detail.total > detail.done else "done"
            lines.append(f"{meter(detail, width, indent=2)}  {left}")
    return lines


def gpu_total(campaigns: list[Campaign], results: dict, estimator: Estimator, now: float) -> str:
    statuses = []
    for campaign in campaigns:
        for name, (specs, runs) in grouped(campaign, results[campaign.name], device).items():
            if name == "GPU":
                statuses.append(build_status("", campaign.name, specs, runs, estimator, now))
    left = sum(status.total - status.done for status in statuses)
    remaining = sum(status.remaining for status in statuses)
    return f"ALL GPU WORK: {left} runs left, ~{duration(remaining)}; without pauses it ends ~{finish_time(remaining, now)}"


def render(campaigns: list[Campaign], cache: RunCache, now: float, width: int, details: bool = False) -> str:
    estimator = Estimator()
    results = {}
    for campaign in campaigns:
        results[campaign.name] = [cache.get(campaign.root, spec) for spec in campaign.specs]
        for spec, run in zip(campaign.specs, results[campaign.name]):
            if run is not None:
                estimator.add(campaign.name, spec, run)
    lines = [f"Pair-Aware Learning  {datetime.fromtimestamp(now):%d/%m/%Y %H:%M:%S}", "", "EXPLORATORY"]
    for campaign in campaigns:
        if campaign.name == OFFICIAL:
            lines += ["", "OFFICIAL" if campaign.frozen else "OFFICIAL (draft plan, not frozen)"]
        lines += campaign_lines(campaign, results[campaign.name], estimator, now, width, details)
    if all(campaign.name != OFFICIAL for campaign in campaigns):
        lines += ["", "OFFICIAL", "configs/official.yaml does not exist yet"]
    lines += ["", gpu_total(campaigns, results, estimator, now)]
    return "\n".join(lines)


def parse(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="tools/progress.py")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--interval", type=float, default=10.0)
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = parse(arguments)
    project = project or default_project()
    cache = RunCache()
    while True:
        try:
            columns = shutil.get_terminal_size((140, 40)).columns
            text = render(load_campaigns(project), cache, time.time(), columns, options.details)
        except CampaignError as error:
            text = f"error: {error}"
        if options.once:
            print(text)
            return 0
        sys.stdout.write(f"\033[H\033[2J{text}\n\nRefreshes every {options.interval:g}s. Ctrl+C closes only this view.\n")
        sys.stdout.flush()
        try:
            time.sleep(options.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())

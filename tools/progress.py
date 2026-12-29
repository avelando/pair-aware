import argparse
import math
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from statistics import fmean
from typing import Any, TextIO

from campaign import ROOT, campaign_dirs, lifecycle, number, read_events, read_json, state_for, timestamp
from tqdm import tqdm

IDENTITY = ("corpus", "model", "strategy", "loss", "configuration", "seed")
FINISHED_EVENTS = {"finished", "complete", "completed", "done", "success", "succeeded"}
SKIPPED_EVENTS = {"skip", "skipped", "reused"}
COLLAPSED = {"finished", "drained", "interrupted", "failed", "lost"}
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
Block = tuple[str, str, str]


def fraction_for(configuration: str) -> float:
    match = re.match(r"fraction_(\d{3})(?:-|$)", configuration)
    return int(match[1]) / 100 if match else 1.0


@dataclass(frozen=True)
class Run:
    corpus: str
    model: str
    strategy: str
    loss: str
    configuration: str
    seed: int | str
    fraction: float

    @property
    def block(self) -> Block:
        return self.corpus, self.model, "full" if self.fraction == 1 else "reduced"

    @property
    def measurement(self) -> tuple[str, str, float]:
        return self.corpus, self.model, self.fraction


def run_from(value: Any) -> Run | None:
    if not isinstance(value, dict) or not all(key in value for key in IDENTITY):
        return None
    corpus, model, strategy, loss, configuration = (str(value[key]) for key in IDENTITY[:-1])
    seed = value["seed"]
    if type(seed) is not int and not isinstance(seed, str):
        return None
    fraction = value.get("fraction")
    if not isinstance(fraction, (float, int)) or not 0 < fraction <= 1:
        fraction = fraction_for(configuration)
    if not 0 < fraction <= 1:
        return None
    return Run(corpus, model, strategy, loss, configuration, seed, float(fraction))


def load_plan(path: Path) -> list[Run]:
    runs = read_json(path).get("runs")
    plan = [run_from(item) for item in runs] if isinstance(runs, list) else []
    return [run for run in plan if run]


def manifest_plan(path: Path) -> list[Run]:
    fits = read_json(path).get("fits")
    if not isinstance(fits, list):
        return []
    plan = []
    for fit in fits:
        evaluations = fit.get("evaluations") if isinstance(fit, dict) else None
        if isinstance(evaluations, list) and evaluations and isinstance(evaluations[0], dict):
            identity = evaluations[0].get("identity")
            if isinstance(identity, dict):
                plan.append(run_from({**identity, "fraction": fit.get("nominal_fraction")}))
    return [run for run in plan if run]


@dataclass(frozen=True)
class Entry:
    key: str
    state: dict[str, Any]
    status: str
    age: float | None
    events: list[dict[str, Any]]
    plan: list[Run]


def campaign_of(entry: Entry) -> str:
    return entry.key.rsplit("-", 1)[0]


class Estimator:
    def __init__(self) -> None:
        self.exact: dict[tuple[str, str, float], list[float]] = defaultdict(list)
        self.scaled: dict[tuple[str, str], list[float]] = defaultdict(list)

    def add(self, corpus: str, model: str, fraction: float, seconds: Any) -> None:
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0 or not 0 < fraction <= 1:
            return
        self.exact[corpus, model, fraction].append(seconds)
        self.scaled[corpus, model].append(seconds / fraction)

    def seconds(self, run: Run) -> float | None:
        exact = self.exact.get(run.measurement)
        if exact:
            return fmean(exact)
        scaled = self.scaled.get((run.corpus, run.model))
        return fmean(scaled) * run.fraction if scaled else None

    def read(self, entry: Entry) -> None:
        recorded = set()
        for event in entry.events:
            run = run_from(event.get("identity"))
            if run and event_name(event) in FINISHED_EVENTS | SKIPPED_EVENTS:
                self.add(*run.measurement, event.get("seconds"))
                if event.get("seconds") is not None:
                    recorded.add((run.corpus, run.model, run.configuration))
        values = entry.state.get("run_seconds")
        if not isinstance(values, dict):
            return
        for key, seconds in values.items():
            parts = key.split("/")
            if len(parts) != 3 or tuple(parts) in recorded:
                continue
            corpus, model, configuration = parts
            for value in seconds if isinstance(seconds, list) else [seconds]:
                self.add(corpus, model, fraction_for(configuration), value)


def event_name(event: dict[str, Any]) -> str:
    name = str(event.get("event", "")).lower().replace("-", "_").removeprefix("run_")
    status = str(event.get("status", "")).lower()
    if status in FINISHED_EVENTS | SKIPPED_EVENTS | {"failed", "interrupted"}:
        return status
    return name


def completed(entry: Entry) -> set[Run]:
    started = timestamp(entry.state.get("started_utc"))
    result = set()
    for event in entry.events:
        if event_name(event) not in FINISHED_EVENTS | SKIPPED_EVENTS:
            continue
        observed = timestamp(event.get("time_utc"))
        run = run_from(event.get("identity"))
        if run and (started is None or observed is None or observed >= started):
            result.add(run)
    return result


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def estimate(
    runs: list[Run],
    count: int,
    estimator: Estimator,
    current: Run | None = None,
    elapsed: float = 0,
) -> float | None:
    if len(runs) != count:
        return None
    result = 0.0
    for run in runs:
        seconds = estimator.seconds(run)
        if seconds is None:
            return None
        result += max(0.0, seconds - elapsed) if run == current else seconds
    return result


def elapsed_since(value: Any, now: float) -> float | None:
    started = timestamp(value)
    return None if started is None else max(0.0, now - started)


@dataclass(frozen=True)
class Row:
    title: str
    current: int = 0
    total: int = 0
    tail: str = ""
    failed: bool = False

    @property
    def has_bar(self) -> bool:
        return self.total > 0


def current_row(entry: Entry, current: dict[str, Any], run: Run | None) -> Row:
    context = f"{current.get('phase', '?')} epoch {current.get('epoch', '?')}/{current.get('epochs', '?')}"
    if run:
        context += f" {run.corpus} {run.model} {run.strategy} {run.loss} {run.fraction:g} seed={run.seed}"
    return Row(
        f"  {entry.key} run",
        number(current.get("step")),
        number(current.get("steps")),
        context,
    )


def entry_rows(entry: Entry, now: float, estimator: Estimator, details: bool) -> tuple[Row, Row | None, list[Row]]:
    state = entry.state
    raw_current = state.get("current")
    current = raw_current if isinstance(raw_current, dict) else {}
    identity = current.get("identity")
    if isinstance(identity, dict) and "fraction" in current:
        identity = {**identity, "fraction": current["fraction"]}
    run = run_from(identity)
    counted = number(state.get("done")) + number(state.get("skipped"))
    total = number(state.get("total"))
    failure_count = number(state.get("failed"))
    failed = bool(failure_count or entry.status == "failed")
    summary = f"{entry.key} {entry.status}"
    if failed:
        summary += f" FAILED={failure_count}"
    ended = timestamp(state.get("finished_utc"))
    elapsed = elapsed_since(state.get("started_utc"), ended if ended is not None else now)
    done = completed(entry)
    pending = [item for item in entry.plan if item not in done]
    run_elapsed = elapsed_since(current.get("started_utc"), now) or 0.0
    left = estimate(pending, max(0, total - counted), estimator, run, run_elapsed) if total else None
    if total and counted >= total:
        left = 0.0
    tail = f"elapsed {duration(elapsed)} left {duration(left)}"
    end = "unknown"
    if entry.status == "finished" and ended is not None:
        end = f"{datetime.fromtimestamp(ended):%d %b %H:%M}"
    elif left is not None and entry.status in {"running", "silent"}:
        with suppress(OverflowError):
            end = f"{datetime.fromtimestamp(now) + timedelta(seconds=left):%d %b %H:%M}"
    tail += f" end {end}"
    collapsed = entry.status in COLLAPSED and not details
    if collapsed:
        return Row(f"{summary} {counted}/{total}", tail=tail, failed=failed), None, []
    blocks = Counter(item.block for item in entry.plan)
    block_done = Counter(item.block for item in done if item in entry.plan)
    if total and counted >= total:
        block_done = blocks
    blocks_pending: dict[Block, list[Run]] = defaultdict(list)
    for item in pending:
        blocks_pending[item.block].append(item)
    ordered = sorted(blocks, key=lambda block: (block != (run.block if run else None), -block_done[block], block))
    rows = []
    for block in ordered:
        remaining = blocks[block] - block_done[block]
        block_left = estimate(blocks_pending[block], remaining, estimator, run, run_elapsed) if remaining else 0.0
        label = f"  {entry.key} {' '.join(block)}"
        rows.append(Row(label, block_done[block], blocks[block], f"left {duration(block_left)}"))
    run_row = current_row(entry, current, run) if current else None
    return Row(summary, counted, total, tail, failed), run_row, rows


def frozen_plan(root: Path, entries: list[Entry], estimator: Estimator) -> Row | None:
    plan = manifest_plan(root / "configs/official.manifest.json")
    if not plan or any(entry.state.get("mode") == "official" for entry in entries):
        return None
    remaining = estimate(plan, len(plan), estimator)
    return Row(f"Official frozen plan {len(plan)} runs", tail=f"estimate {duration(remaining)}")


def snapshot(root: Path, inventory: Path | None, now: float, details: bool) -> list[Row]:
    available = read_json(inventory) if inventory else {}
    container_states = available.get("containers")
    if not isinstance(container_states, dict):
        container_states = None
    paths = campaign_dirs(root)
    found = set(container_states or {})
    entries = []
    for key in sorted(set(paths) | found):
        path = paths.get(key, root / "artifacts/campaigns" / key)
        state = state_for(path)
        container = container_states.get(key, "gone") if container_states is not None else None
        status, age = lifecycle(state, container, now)
        plan = load_plan(path / "plan.json")
        events = list(read_events(path / "events.jsonl"))
        entries.append(Entry(key, state, status, age, events, plan))
    entries.sort(key=lambda entry: (entry.status in COLLAPSED, not entry.key.endswith("-gpu"), entry.key))
    all_gpu = [entry for entry in entries if entry.key.endswith("-gpu")]
    gpu = next((entry for entry in all_gpu if entry.status not in COLLAPSED), all_gpu[0] if all_gpu else None)
    gpu_label = "idle" if gpu is None else f"{gpu.key} {gpu.status}"
    gpu_age = "unknown" if gpu is None or gpu.age is None else f"{gpu.age:.0f}s"
    header = Row(f"{datetime.fromtimestamp(now):%H:%M:%S}  GPU {gpu_label}  heartbeat {gpu_age}")
    everything = Estimator()
    own: dict[str, Estimator] = defaultdict(Estimator)
    for entry in entries:
        everything.read(entry)
        own[campaign_of(entry)].read(entry)
    active: list[Row] = []
    current: list[Row] = []
    blocks: list[Row] = []
    past: list[Row] = []
    past_blocks: list[Row] = []
    for entry in entries:
        total, run, block_rows = entry_rows(entry, now, own[campaign_of(entry)], details)
        if entry.status in COLLAPSED:
            past.append(total)
            past_blocks.extend(block_rows)
        else:
            active.append(total)
            blocks.extend(block_rows)
        if run:
            current.append(run)
    frozen = frozen_plan(root, entries, everything)
    plan_rows = [frozen] if frozen else []
    if not entries and not plan_rows:
        plan_rows.append(Row("No campaigns"))
    return [header, *active, *current, *plan_rows, *blocks, *past, *past_blocks]


def clean(value: str) -> str:
    return CONTROL.sub(" ", value)


def compact(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[: max(0, limit - 1)] + "…"


class Display:
    def __init__(self, output: TextIO) -> None:
        self.output = output
        self.bars: dict[int, tqdm] = {}
        self.sink = StringIO()
        self.height = 0

    def format(self, position: int, row: Row, width: int) -> str:
        title, tail = clean(row.title), clean(row.tail)
        if not row.has_bar:
            return compact("  ".join(filter(None, (title, tail))), width)
        if position not in self.bars:
            self.bars[position] = tqdm(
                total=row.total,
                position=position,
                file=self.sink,
                leave=False,
                delay=float("inf"),
                ascii=False,
            )
        bar = self.bars[position]
        counts = f"{row.current}/{row.total}"
        room = max(1, width - len(counts) - 8)
        title = compact(title, min(len(title), max(12, room // 3)) if tail else room)
        slots = max(0, room - len(title))
        tail = compact(tail, slots) if tail and slots else ""
        suffix = f" {tail}" if tail else ""
        bar.n, bar.total, bar.ncols = row.current, row.total, width - len(suffix)
        bar.bar_format = "{desc} {n_fmt}/{total_fmt} |{bar}|"
        bar.desc = title
        return compact(f"{bar}{suffix}", width)

    def draw(self, rows: list[Row], width: int, height: int) -> None:
        limit = max(1, height - 1)
        if len(rows) > limit:
            visible = max(1, limit - 1)
            hidden = f"{len(rows) - visible} rows hidden"
            rows = [*rows[:visible], Row(hidden)] if limit > 1 else [Row(f"{rows[0].title} ({hidden})")]
        lines = []
        for position, row in enumerate(rows):
            line = self.format(position, row, max(1, width - 1))
            lines.append(f"\x1b[1;31m{line}\x1b[0m" if row.failed else line)
        for position in set(self.bars) - {i for i, row in enumerate(rows) if row.has_bar}:
            self.bars.pop(position).close()
        frame = "\x1b[H" + "\n\r".join(f"{line}\x1b[K" for line in lines)
        if len(lines) < self.height:
            frame += "\x1b[J"
        self.output.write(frame)
        self.output.flush()
        self.height = len(lines)

    def close(self) -> None:
        for bar in self.bars.values():
            bar.close()


def main(arguments: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description="Watch Pair-Aware campaigns")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--inventory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")
    display = Display(sys.stdout)
    live = sys.stdout.isatty() and not args.once
    try:
        if live:
            sys.stdout.write("\x1b[?1049h\x1b[?25l")
        while True:
            rows = snapshot(root, args.inventory, time.time(), args.details)
            size = shutil.get_terminal_size((140, 40))
            if not live:
                width = size.columns if sys.stdout.isatty() else 200
                print("\n".join(display.format(index, row, width) for index, row in enumerate(rows)))
                return 0
            display.draw(rows, size.columns, size.lines)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        display.close()
        if live:
            sys.stdout.write("\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())

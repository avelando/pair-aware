import argparse
import json
import traceback
from contextlib import nullcontext
from pathlib import Path

from pair_aware.experiments import access
from pair_aware.experiments.cli import add_filters, base_parser, matches
from pair_aware.experiments.config import Campaign, load_campaign
from pair_aware.experiments.errors import EXIT_FAILED, EXIT_SIGNAL, CampaignError, StaleRunError
from pair_aware.experiments.execute import Context, execute, utc_now
from pair_aware.experiments.gitstate import current_commit
from pair_aware.experiments.gpu import GpuGuard, gpu_lock
from pair_aware.experiments.hashing import source_hashes, value_sha256
from pair_aware.experiments.matrix import RunSpec, expand, used_corpora
from pair_aware.experiments.progress import Progress
from pair_aware.experiments.project import Project, default_project
from pair_aware.experiments.quiet import quiet_libraries
from pair_aware.experiments.signals import Interrupted, SignalGuard
from pair_aware.experiments.store import MATCHING, STALE, remove_leftovers, run_state, stored_seconds
from pair_aware.results import write_run


def parse(arguments: list[str] | None) -> argparse.Namespace:
    parser = base_parser("run")
    parser.add_argument("--mode", choices=("exploratory", "official"), required=True)
    add_filters(parser)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cpu", "gpu"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    options = parser.parse_args(arguments)
    if options.overwrite and options.mode == "official":
        parser.error("--overwrite is not allowed in official mode")
    if options.limit is not None and options.limit < 1:
        parser.error("--limit must be positive")
    return options


def selected(spec: RunSpec, options: argparse.Namespace) -> bool:
    wanted = {None: True, "cpu": not spec.is_transformer, "gpu": spec.is_transformer}
    return wanted[options.device] and matches(spec, options)


def output_root(project: Project, campaign: Campaign, mode: str) -> Path:
    if mode == "official":
        return project.official_dir / "runs"
    return project.artifacts_dir / "exploratory" / campaign.name


class Session:
    def __init__(self, options, project: Project, signals: SignalGuard):
        self.options = options
        self.project = project
        self.signals = signals
        self.campaign = load_campaign(options.config, project.corpora_config)
        self.specs = expand(self.campaign)
        authorization = self.authorize() if options.mode == "official" else None
        self.context = Context(project, options.cache_dir or project.cache_dir, authorization)
        self.commit = authorization.commit if authorization else current_commit(project.root)
        self.root = output_root(project, self.campaign, options.mode)
        self.source_sha256 = value_sha256(source_hashes(project.root, project.source_dir))
        self.corpora_sha256: dict[str, str] = {}
        self.guard = GpuGuard()
        self.failed = 0

    def authorize(self) -> access.Authorization:
        return access.authorize(self.project, self.options.config, len(self.specs), used_corpora(self.specs))

    def corpus_hash(self, corpus: str) -> str:
        if corpus not in self.corpora_sha256:
            self.corpora_sha256[corpus] = access.corpus_sha256(self.project, corpus)
        return self.corpora_sha256[corpus]

    def targets(self, spec: RunSpec) -> list[tuple[str, str]]:
        external = spec.external if self.context.authorization else ()
        return [(spec.corpus, spec.language), *external]

    def records(self, spec: RunSpec) -> dict[str, dict]:
        records = {}
        for corpus, _ in self.targets(spec):
            hashes = {name: self.corpus_hash(name) for name in sorted({spec.corpus, corpus})}
            record = {"mode": self.options.mode, "corpus_sha256": hashes, "source_sha256": self.source_sha256}
            record["fingerprint"] = value_sha256([spec.resolved(), corpus, hashes, self.source_sha256])
            records[corpus] = record
        return records

    def states(self, spec: RunSpec) -> list[str]:
        records = self.records(spec)
        return [
            run_state(self.root, spec.identity(corpus, language), records[corpus]["fingerprint"])
            for corpus, language in self.targets(spec)
        ]

    def check_stale(self, specs: list[RunSpec]) -> None:
        if self.options.overwrite:
            return
        stale = [spec for spec in specs if STALE in self.states(spec)]
        if stale:
            hint = " Use --overwrite to replace them." if self.options.mode == "exploratory" else ""
            names = ", ".join("/".join(map(str, spec.identity().values())) for spec in stale[:3])
            raise StaleRunError(f"{len(stale)} completed runs have another fingerprint, e.g. {names}.{hint}")

    def record_failure(self, spec: RunSpec) -> None:
        path = self.project.artifacts_dir / "failures" / f"{self.campaign.name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "identity": spec.identity(),
            "mode": self.options.mode,
            "commit": self.commit,
            "time_utc": utc_now(),
            "traceback": traceback.format_exc(),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def run_one(self, spec: RunSpec) -> float:
        for corpus, language in self.targets(spec):
            remove_leftovers(self.root, spec.identity(corpus, language))
        outcomes = execute(self.context, spec, self.records(spec), self.commit)
        with self.signals.deferred():
            for outcome in outcomes:
                write_run(
                    self.root,
                    outcome.identity,
                    outcome.config,
                    outcome.metrics,
                    outcome.predictions,
                    outcome.history,
                    outcome.runtime,
                    overwrite=True,
                )
        return outcomes[-1].runtime["total_seconds"]

    def attempt(self, spec: RunSpec, progress: Progress) -> None:
        if spec.is_transformer:
            self.guard.check()
        try:
            seconds = self.run_one(spec)
        except Exception:
            self.failed += 1
            self.record_failure(spec)
            progress.report(spec, "failed")
            return
        progress.record(spec, seconds)
        progress.report(spec, f"completed in {seconds:.1f}s")

    def run(self) -> int:
        specs = [spec for spec in self.specs if selected(spec, self.options)]
        if not specs:
            print("No runs match the selection")
            return 0
        self.check_stale(specs)
        completed = [spec for spec in specs if all(state == MATCHING for state in self.states(spec))]
        pending = [spec for spec in specs if spec not in completed][: self.options.limit]
        progress = Progress(completed + pending)
        for spec in completed:
            progress.record(spec, stored_seconds(self.root, spec.identity()))
        for spec in completed:
            progress.report(spec, "skipped")
        needs_gpu = any(spec.is_transformer for spec in pending)
        if needs_gpu:
            quiet_libraries()
        with gpu_lock(self.project.artifacts_dir) if needs_gpu else nullcontext():
            for spec in pending:
                self.attempt(spec, progress)
        if self.failed:
            print(f"{self.failed} runs failed; see artifacts/failures/{self.campaign.name}.jsonl")
        return EXIT_FAILED if self.failed else 0


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = parse(arguments)
    with SignalGuard().installed() as signals:
        try:
            return Session(options, project or default_project(), signals).run()
        except CampaignError as error:
            print(f"error: {error}")
            return error.exit_code
        except Interrupted as interrupted:
            print(f"Interrupted by signal {interrupted.number}; the current run was not written")
            return EXIT_SIGNAL + interrupted.number


if __name__ == "__main__":
    raise SystemExit(main())

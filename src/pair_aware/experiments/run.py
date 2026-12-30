import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from pair_aware.experiments import access, preflight
from pair_aware.experiments.campaign_state import CampaignState, campaign_lock
from pair_aware.experiments.cli import add_filters, base_parser, matches
from pair_aware.experiments.config import Campaign, load_campaign
from pair_aware.experiments.errors import (
    EXIT_FAILED,
    EXIT_SIGNAL,
    CampaignError,
    ConfigError,
    PreflightError,
    StaleRunError,
)
from pair_aware.experiments.execute import Context, execute
from pair_aware.experiments.gitstate import current_commit
from pair_aware.experiments.gpu import GpuGuard, gpu_lock
from pair_aware.experiments.hashing import bytes_sha256, library_versions, source_hashes, value_sha256
from pair_aware.experiments.inputs import check_prepared
from pair_aware.experiments.manifest import manifest
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.project import Project, default_project
from pair_aware.experiments.quiet import quiet_libraries
from pair_aware.experiments.resources import require_resources
from pair_aware.experiments.signals import Interrupted, SignalGuard
from pair_aware.experiments.store import (
    COMPLETE,
    CORRUPTED,
    INCOMPATIBLE,
    INTERRUPTED,
    clear_interrupted,
    inspect_run,
    quarantine,
)
from pair_aware.results.atomic import write_atomic
from pair_aware.results.layout import FROZEN_MODES, OFFICIAL, SUPPLEMENTARY
from pair_aware.results.loader import read_run
from pair_aware.results.writer import run_directory, write_run


def parse(arguments: list[str] | None) -> argparse.Namespace:
    parser = base_parser("run")
    parser.add_argument("--mode", choices=("exploratory", *FROZEN_MODES), required=True)
    add_filters(parser)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--quarantine", action="store_true")
    parser.add_argument("--allow-visible-evaluation", action="store_true", help="For exploratory development tests")
    parser.add_argument("--cpu-transformers", action="store_true", help="Include tiny Transformers on a CPU-only host")
    options = parser.parse_args(arguments)
    if options.cpu_transformers and options.device != "cpu":
        parser.error("--cpu-transformers requires --device cpu")
    if options.limit is not None and options.limit < 1:
        parser.error("--limit must be positive")
    return options


def selected(spec: RunSpec, options: argparse.Namespace) -> bool:
    device_match = (
        spec.is_transformer if options.device == "gpu" else not spec.is_transformer or options.cpu_transformers
    )
    return device_match and matches(spec, options)


def output_root(project: Project, campaign: Campaign, mode: str) -> Path:
    if mode == OFFICIAL:
        return project.official_dir / "runs"
    if mode == SUPPLEMENTARY:
        return project.supplementary_dir / campaign.name / "runs"
    return project.artifacts_dir / "exploratory" / campaign.name


def check_mode(config: Path, mode: str) -> None:
    if mode in FROZEN_MODES and (config.resolve().parent.name == SUPPLEMENTARY) != (mode == SUPPLEMENTARY):
        raise ConfigError(f"{config.name} cannot run in {mode} mode")


class Session:
    def __init__(self, options: argparse.Namespace, project: Project, signals: SignalGuard) -> None:
        self.options = options
        self.project = project
        self.signals = signals
        check_mode(options.config, options.mode)
        self.campaign = load_campaign(options.config, project.corpora_config)
        self.specs = expand(self.campaign)
        self.root = output_root(project, self.campaign, options.mode)
        self.guard = GpuGuard()
        self.commit = current_commit(project.root)
        self.context = Context(project, self.root, options.device, options.mode)
        self.locked: dict = {}
        self.fits: dict[str, dict] = {}

    def prepare(self) -> None:
        if self.options.cpu_transformers and torch.cuda.is_available():
            raise PreflightError("--cpu-transformers requires a CPU-only environment")
        if self.options.mode in FROZEN_MODES:
            grant, self.locked, document = access.authorize(
                self.project, self.options.config, self.specs, self.root, self.options.device, self.guard
            )
            self.context.authorization = grant
            self.commit = grant.commit
        else:
            sources = source_hashes(self.project.root, self.project.source_dir)
            self.locked = {
                "corpora_sha256": {
                    corpus: preflight.corpus_snapshot(self.project, corpus, True, False)
                    for corpus in sorted({spec.corpus for spec in self.specs})
                },
                "sources_sha256": sources,
                "versions": library_versions(),
            }
            document = manifest(self.specs, self.locked, {}, official=False)
        self.fits = {fit["id"]: fit for fit in document["fits"]}

    def targets(self, spec: RunSpec) -> list[dict]:
        targets = self.fits[spec.fit_id]["evaluations"]
        all_hashes = self.locked["corpora_sha256"]
        source = value_sha256(self.locked["sources_sha256"])
        return [
            target
            | {
                "source_sha256": source,
                "corpus_sha256": {name: all_hashes[name] for name in {spec.corpus, target["identity"]["corpus"]}},
            }
            for target in targets
        ]

    def stale_pairs(self, directory: Path) -> str:
        if self.context.authorization is None:
            try:
                check_prepared(self.project.pair_store, read_run(self.root, directory).config["pair_artifacts"])
            except CampaignError as error:
                return str(error)
        return ""

    def inspect(self, spec: RunSpec) -> tuple[list[dict], list[dict]]:
        pending, complete = [], []
        for target in self.targets(spec):
            identity = target["identity"]
            directory = run_directory(self.root, identity)
            status, reason = inspect_run(self.root, identity, target["fingerprint"], target["rows_sha256"])
            if status == COMPLETE and (stale := self.stale_pairs(directory)):
                status, reason = INCOMPATIBLE, stale
            if status == COMPLETE:
                complete.append(target)
                continue
            if status in (INCOMPATIBLE, CORRUPTED):
                if not self.options.quarantine:
                    raise StaleRunError(
                        f"{status.capitalize()} run {directory}: {reason}. Use --quarantine to move it."
                    )
                quarantine(self.root, identity, self.project.artifacts_dir / "quarantine")
            pending.append(target | {"interrupted": status == INTERRUPTED})
        return pending, complete

    def check_frozen(self, spec: RunSpec) -> None:
        if self.context.authorization is not None:
            access.recheck(self.context.authorization, self.locked)
            corpora = {spec.corpus, *(name for name, _ in spec.external)}
            for corpus in corpora:
                current = preflight.corpus_snapshot(self.project, corpus, corpus == spec.corpus, True)
                if current != self.locked["corpora_sha256"][corpus]:
                    raise PreflightError(f"Corpus manifest changed after preflight: {corpus}")
            check_prepared(self.project.pair_store, self.fits[spec.fit_id]["pair_artifacts"])
            model = self.locked["models"].get(spec.model)
            if model and "files_sha256" in model and preflight.model_revisions([spec])[spec.model] != model:
                raise PreflightError(f"Local model changed after preflight: {spec.model}")

    def execute_fit(
        self,
        spec: RunSpec,
        state: CampaignState,
        pending: list[dict],
        complete: list[dict],
    ) -> float:
        for target in pending:
            if target["interrupted"]:
                clear_interrupted(self.root, target["identity"])
        fit = self.fits[spec.fit_id]
        outcomes, held_out = execute(self.context, spec, pending, fit, state.progress, self.commit)
        self.check_frozen(spec)
        with self.signals.deferred():
            if held_out is not None:
                for target in complete:
                    existing = read_run(self.root, run_directory(self.root, target["identity"]))
                    if existing.config["validation_predictions_sha256"] != bytes_sha256(held_out):
                        raise StaleRunError(
                            f"Validation predictions differ from a completed evaluation of {spec.fit_id}"
                        )
                path = self.project.artifacts_dir / "validation_predictions" / f"{spec.fit_id}.csv"
                write_atomic(path, held_out)
            for outcome in outcomes:
                write_run(
                    self.root,
                    outcome.identity,
                    outcome.config,
                    outcome.metrics,
                    outcome.predictions,
                    outcome.history,
                    outcome.runtime,
                )
        return float(outcomes[0].runtime["total_seconds"])

    def attempts(self, specs: list[RunSpec], state: CampaignState) -> tuple[str, str]:
        self.prepare()
        queue = []
        for spec in specs:
            pending, complete = self.inspect(spec)
            if pending:
                queue.append((spec, pending, complete))
            else:
                stored = read_run(self.root, run_directory(self.root, complete[0]["identity"]))
                state.result(spec, "run_skipped", stored.runtime["total_seconds"])
        failures = consecutive = 0
        for index, (spec, pending, complete) in enumerate(queue):
            if state.drain_requested() or index == self.options.limit:
                return "drained", "Stopped before the next fit"
            self.check_frozen(spec)
            require_resources(self.project, self.root, self.options.device, self.guard)
            state.start(spec)
            try:
                seconds = self.execute_fit(spec, state, pending, complete)
            except (PreflightError, StaleRunError):
                raise
            except Exception as error:
                failures += 1
                consecutive += 1
                state.result(spec, "run_failed", message=f"{type(error).__name__}: {error}")
                if consecutive >= 3:
                    return "failed", "Three consecutive fits failed"
            else:
                consecutive = 0
                state.result(spec, "run_finished", seconds)
        return ("failed", f"{failures} fits failed") if failures else ("finished", "")

    def run(self) -> int:
        if (
            self.options.mode == "exploratory"
            and (self.project.evaluation_dir.exists() or self.project.evaluation_dir.is_symlink())
            and not self.options.allow_visible_evaluation
        ):
            raise PreflightError("Exploratory mode requires data/evaluation to be absent")
        specs = [spec for spec in self.specs if selected(spec, self.options)]
        directory = self.project.artifacts_dir / "campaigns" / f"{self.campaign.name}-{self.options.device}"
        exclusive_transformers = (
            campaign_lock(directory.with_name(f"{self.campaign.name}-gpu"))
            if self.options.cpu_transformers
            else nullcontext()
        )
        with campaign_lock(directory), exclusive_transformers:
            state = CampaignState(
                directory,
                self.campaign.name,
                self.options.device,
                self.options.mode,
                preflight.relative_to_root(self.project.root, self.options.config),
                self.commit,
                specs,
            )
            try:
                gpu = self.options.device == "gpu"
                if gpu:
                    quiet_libraries()
                with gpu_lock(self.project.artifacts_dir) if gpu else nullcontext():
                    status, message = self.attempts(specs, state)
            except Interrupted as error:
                state.close("interrupted", f"Interrupted by signal {error.number}")
                raise
            except Exception as error:
                state.close("failed", str(error))
                raise
            else:
                state.close(status, message)
                if message:
                    print(message)
                return EXIT_FAILED if status == "failed" else 0


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = parse(arguments)
    with SignalGuard().installed() as signals:
        try:
            return Session(options, project or default_project(), signals).run()
        except CampaignError as error:
            print(f"error: {error}")
            return error.exit_code
        except (OSError, ValueError) as error:
            print(f"error: {error}")
            return EXIT_FAILED
        except Interrupted as interrupted:
            print(f"Interrupted by signal {interrupted.number}")
            return EXIT_SIGNAL + interrupted.number


if __name__ == "__main__":
    raise SystemExit(main())

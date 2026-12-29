from pathlib import Path

from pair_aware.experiments.cli import base_parser
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError, PreflightError
from pair_aware.experiments.gitstate import current_commit
from pair_aware.experiments.hashing import bytes_sha256
from pair_aware.experiments.inputs import pair_artifacts, recorded_artifact, training_subset
from pair_aware.experiments.manifest import manifest, manifest_path, pairs_by_fit
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.preflight import lock_path, snapshot
from pair_aware.experiments.project import Project, default_project
from pair_aware.pairing import PAIR_STRATEGIES
from pair_aware.results.atomic import write_atomic
from pair_aware.results.writer import encode_json
from pair_aware.schema import load_development


def frozen_pairs(project: Project, specs: list[RunSpec]) -> dict[str, list[dict]]:
    records = {}
    for corpus in sorted({spec.corpus for spec in specs if spec.strategy in PAIR_STRATEGIES}):
        train, _ = load_development(corpus, project.development_dir)
        for spec in specs:
            if spec.corpus == corpus and spec.strategy in PAIR_STRATEGIES:
                artifacts = pair_artifacts(training_subset(train, spec), spec, project.pair_store)
                records[spec.fit_id] = [recorded_artifact(artifact, project.pair_store) for artifact in artifacts]
    return records


def freeze(project: Project, config: Path) -> dict:
    specs = expand(load_campaign(config, project.corpora_config))
    commit = current_commit(project.root)
    if commit is None:
        raise PreflightError("Cannot determine the Git commit at freeze")
    locked = snapshot(project, config, specs)
    pairs = frozen_pairs(project, specs)
    planned = manifest(specs, locked, pairs)
    content = encode_json(planned).encode()
    locked.update(freeze_commit=commit, manifest_sha256=bytes_sha256(content), pair_artifacts=pairs_by_fit(pairs))
    write_atomic(manifest_path(config), content)
    write_atomic(lock_path(config), encode_json(locked).encode())
    return planned["totals"]


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = base_parser("freeze").parse_args(arguments)
    try:
        totals = freeze(project or default_project(), options.config)
        print(f"Froze {totals['conditions']} conditions, {totals['fits']} fits and {totals['evaluations']} evaluations")
    except (CampaignError, ValueError, OSError) as error:
        print(f"error: {error}")
        return error.exit_code if isinstance(error, CampaignError) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

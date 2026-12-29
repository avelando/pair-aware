import os
from contextlib import nullcontext
from pathlib import Path

from pair_aware.experiments import access
from pair_aware.experiments.cli import add_filters, base_parser, matches
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.gpu import GpuGuard, gpu_lock
from pair_aware.experiments.inputs import store_similarity, training_subset
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.project import Project, default_project
from pair_aware.experiments.quiet import quiet_libraries


def subsets(specs: list[RunSpec]) -> list[RunSpec]:
    chosen = {}
    for spec in specs:
        if spec.strategy == "similarity":
            chosen.setdefault((spec.corpus, spec.fraction, spec.seed, spec.lowercase), spec)
    return list(chosen.values())


def prepare(project: Project, specs: list[RunSpec], cache_dir: Path) -> None:
    for number, spec in enumerate(specs, start=1):
        train, _ = access.load_development(project, spec.corpus)
        store_similarity(training_subset(train, spec), cache_dir)
        print(f"{number}/{len(specs)} {spec.corpus} fraction={spec.fraction} seed={spec.seed}", flush=True)


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    parser = base_parser("prepare_similarity")
    add_filters(parser, ("corpus", "seed"))
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--cache-dir", type=Path)
    options = parser.parse_args(arguments)
    project = project or default_project()
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        campaign = load_campaign(options.config, project.corpora_config)
        specs = subsets([spec for spec in expand(campaign) if matches(spec, options)])
        quiet_libraries()
        with gpu_lock(project.artifacts_dir) if options.device == "gpu" else nullcontext():
            if options.device == "gpu":
                GpuGuard().check()
            prepare(project, specs, options.cache_dir or project.cache_dir)
    except CampaignError as error:
        print(f"error: {error}")
        return error.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

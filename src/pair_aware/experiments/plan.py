from pair_aware.experiments.cli import base_parser
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.matrix import expand
from pair_aware.experiments.project import Project, default_project


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = base_parser("plan").parse_args(arguments)
    project = project or default_project()
    try:
        specs = expand(load_campaign(options.config, project.corpora_config))
    except CampaignError as error:
        print(f"error: {error}")
        return error.exit_code
    external = sum(len(spec.external) for spec in specs)
    conditions = len({(spec.corpus, spec.model, spec.strategy, spec.loss, spec.configuration) for spec in specs})
    print(f"{conditions} conditions, {len(specs)} fits, {len(specs) + external} official evaluations")
    for spec in specs:
        print("/".join(str(value) for value in spec.identity().values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

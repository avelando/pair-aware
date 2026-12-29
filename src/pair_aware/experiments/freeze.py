import json

from pair_aware.experiments import access
from pair_aware.experiments.cli import base_parser
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.matrix import expand, used_corpora
from pair_aware.experiments.preflight import lock_path, snapshot
from pair_aware.experiments.project import Project, default_project


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = base_parser("freeze").parse_args(arguments)
    project = project or default_project()
    try:
        specs = expand(load_campaign(options.config, project.corpora_config))
        corpora = {corpus: access.corpus_sha256(project, corpus) for corpus in used_corpora(specs)}
        state = snapshot(project, options.config, len(specs), corpora)
    except CampaignError as error:
        print(f"error: {error}")
        return error.exit_code
    path = lock_path(options.config)
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Froze {len(specs)} runs in {path.name}; commit it before official runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

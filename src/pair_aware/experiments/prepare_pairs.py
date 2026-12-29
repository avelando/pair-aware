from collections import defaultdict

from pair_aware.experiments.cli import base_parser
from pair_aware.experiments.config import load_campaign
from pair_aware.experiments.errors import CampaignError
from pair_aware.experiments.inputs import model_frame, pair_artifacts, training_subset
from pair_aware.experiments.matrix import RunSpec, expand
from pair_aware.experiments.project import Project, default_project
from pair_aware.pairing import ensure_embeddings
from pair_aware.schema import load_development


def main(arguments: list[str] | None = None, project: Project | None = None) -> int:
    options = base_parser("prepare_pairs").parse_args(arguments)
    project = project or default_project()
    try:
        campaign = load_campaign(options.config, project.corpora_config)
        by_corpus: dict[str, list[RunSpec]] = defaultdict(list)
        for spec in expand(campaign):
            by_corpus[spec.corpus].append(spec)
        for corpus, specs in by_corpus.items():
            train, _ = load_development(corpus, project.development_dir)
            texts = model_frame(train, campaign.corpora[corpus].lowercase)["text"].tolist()
            encoded = ensure_embeddings(texts, project.pair_store)
            keys = {
                artifact.key
                for spec in specs
                for artifact in pair_artifacts(
                    training_subset(train, spec), spec, project.pair_store, require_prepared=False
                )
            }
            print(f"{corpus}: {encoded} texts encoded, {len(keys)} pair artifacts prepared", flush=True)
    except (CampaignError, OSError, ValueError) as error:
        print(f"error: {error}")
        return error.exit_code if isinstance(error, CampaignError) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

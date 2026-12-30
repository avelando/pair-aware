from dataclasses import dataclass
from pathlib import Path

from pair_aware.paths import PROJECT_ROOT


@dataclass(frozen=True)
class Project:
    root: Path

    @property
    def corpora_config(self) -> Path:
        return self.root / "configs" / "corpora.yaml"

    @property
    def development_dir(self) -> Path:
        return self.root / "data" / "development"

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "data" / "evaluation"

    @property
    def manifest_dir(self) -> Path:
        return self.root / "data" / "manifests"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def official_dir(self) -> Path:
        return self.root / "results" / "official"

    @property
    def supplementary_dir(self) -> Path:
        return self.root / "results" / "supplementary"

    @property
    def source_dir(self) -> Path:
        return self.root / "src"

    @property
    def uv_lock(self) -> Path:
        return self.root / "uv.lock"

    @property
    def containerfile(self) -> Path:
        return self.root / "containers" / "Containerfile"

    @property
    def pair_store(self) -> Path:
        return self.artifacts_dir / "cache" / "pairs"


def default_project() -> Project:
    return Project(PROJECT_ROOT)

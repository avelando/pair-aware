from dataclasses import dataclass
from pathlib import Path

from pair_aware.paths import ARTIFACTS_DIR, CONFIG_DIR, OFFICIAL_DIR, PROCESSED_DIR, PROJECT_ROOT


@dataclass(frozen=True)
class Project:
    root: Path
    processed_dir: Path
    corpora_config: Path
    artifacts_dir: Path
    official_dir: Path

    @property
    def source_dir(self) -> Path:
        return self.root / "src" / "pair_aware"

    @property
    def uv_lock(self) -> Path:
        return self.root / "uv.lock"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_dir / "cache"


def default_project() -> Project:
    return Project(PROJECT_ROOT, PROCESSED_DIR, CONFIG_DIR / "corpora.yaml", ARTIFACTS_DIR, OFFICIAL_DIR)

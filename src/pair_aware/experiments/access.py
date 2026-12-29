import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from pair_aware.data.storage import read_examples
from pair_aware.experiments import preflight
from pair_aware.experiments.errors import PreflightError
from pair_aware.experiments.gitstate import current_commit
from pair_aware.experiments.gpu import GpuGuard
from pair_aware.experiments.hashing import file_sha256, source_hashes
from pair_aware.experiments.manifest import manifest_path
from pair_aware.experiments.matrix import RunSpec
from pair_aware.experiments.project import Project
from pair_aware.experiments.resources import require_resources
from pair_aware.schema import require_split

_GRANT = object()


@dataclass(frozen=True)
class Authorization:
    project: Project
    config: Path
    commit: str
    lock_sha256: str
    manifest_sha256: str
    partitions: Mapping[str, str]
    pid: int
    grant: object

    def __post_init__(self) -> None:
        if self.grant is not _GRANT:
            raise PreflightError("Test data requires an authorization from official preflight")


def check_binding(authorization: Authorization) -> None:
    if authorization.pid != os.getpid() or authorization.grant is not _GRANT:
        raise PreflightError("Test authorization belongs to another process")
    project, config = authorization.project, authorization.config
    if current_commit(project.root) != authorization.commit:
        raise PreflightError("HEAD changed after preflight")
    for path, expected in (
        (preflight.lock_path(config), authorization.lock_sha256),
        (manifest_path(config), authorization.manifest_sha256),
    ):
        if not path.is_file() or file_sha256(path) != expected:
            raise PreflightError(f"{path.name} changed after preflight")


def recheck(authorization: Authorization, locked: dict) -> None:
    check_binding(authorization)
    project = authorization.project
    if source_hashes(project.root, project.source_dir) != locked["sources_sha256"]:
        raise PreflightError("Sources changed after preflight")


def load_test(
    project: Project, corpus: str, authorization: Authorization | None, verify_only: bool = False
) -> pd.DataFrame:
    if not isinstance(authorization, Authorization) or authorization.project != project:
        raise PreflightError("Test data requires an authorization from official preflight")
    check_binding(authorization)
    expected = authorization.partitions.get(corpus)
    if expected is None:
        raise PreflightError(f"Test partition is not authorized for {corpus}")
    path = project.evaluation_dir / corpus / "test.jsonl"
    try:
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise PreflightError(f"Test partition hash mismatch for {corpus}")
            if verify_only:
                return pd.DataFrame()
            frame = read_examples(Path(f"/proc/self/fd/{handle.fileno()}"))
            handle.seek(0)
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise PreflightError(f"Test partition changed while reading {corpus}")
    except (OSError, ValueError) as error:
        raise PreflightError(f"Cannot read test partition for {corpus}: {error}") from error
    require_split(frame, "test")
    return frame


def authorize(
    project: Project, config: Path, specs: list[RunSpec], root: Path, device: str, gpu: GpuGuard
) -> tuple[Authorization, dict, dict]:
    commit, lock_sha256, locked, manifest = preflight.verify(project, config, specs)
    require_resources(project, root, device, gpu)
    partitions = {corpus: item["partition_sha256"]["test"] for corpus, item in locked["corpora_sha256"].items()}
    authorization = Authorization(
        project,
        config.resolve(),
        commit,
        lock_sha256,
        locked["manifest_sha256"],
        MappingProxyType(partitions),
        os.getpid(),
        _GRANT,
    )
    for corpus in partitions:
        load_test(project, corpus, authorization, verify_only=True)
    return authorization, locked, manifest

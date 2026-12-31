import json
import re
from pathlib import Path

from pair_aware.experiments.errors import PreflightError
from pair_aware.experiments.gitstate import changed_paths, current_commit, git
from pair_aware.experiments.hashing import bytes_sha256, file_sha256, library_versions, source_hashes, value_sha256
from pair_aware.experiments.inputs import check_prepared
from pair_aware.experiments.manifest import frozen_records, manifest, manifest_path, pairs_by_fit
from pair_aware.experiments.matrix import RunSpec, used_corpora
from pair_aware.experiments.project import Project
from pair_aware.pairing.embeddings import encoder_identity

DIGEST = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")


def lock_path(config_path: Path) -> Path:
    return config_path.with_suffix(".lock.json")


def relative_to_root(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise PreflightError(f"{path.name} lies outside the project") from error


def required_hash(path: Path, description: str) -> str:
    try:
        return file_sha256(path)
    except OSError as error:
        raise PreflightError(f"Cannot hash {description}: {path}") from error


def parse_document(content: bytes, path: Path, description: str) -> dict:
    try:
        document = json.loads(content)
        if not isinstance(document, dict):
            raise ValueError("Expected a JSON object")
    except ValueError as error:
        raise PreflightError(f"{description} is not valid JSON: {path.name}") from error
    return document


def document_bytes(path: Path, description: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise PreflightError(f"{description} is missing or unreadable: {path.name}") from error


def corpus_manifest(project: Project, corpus: str, expected: str | None = None) -> tuple[dict, str]:
    path = project.manifest_dir / f"{corpus}.json"
    description = f"Corpus manifest for {corpus}"
    content = document_bytes(path, description)
    digest = bytes_sha256(content)
    if expected is not None and expected != digest:
        raise PreflightError(f"Corpus manifest changed after preflight: {corpus}")
    return parse_document(content, path, description), digest


def corpus_snapshot(project: Project, corpus: str, development: bool, official: bool) -> dict:
    document, digest = corpus_manifest(project, corpus)
    hashes, rows = document.get("partition_sha256") or {}, document.get("rows_sha256") or {}
    splits = (("train", "validation") if development else ()) + (("test",) if official else ())
    for name, values in (("partition_sha256", hashes), ("rows_sha256", rows)):
        if not isinstance(values, dict) or any(not DIGEST.fullmatch(str(values.get(split))) for split in splits):
            raise PreflightError(f"Missing or invalid {name} in corpus manifest for {corpus}")
    for split in set(splits) - {"test"}:
        actual = required_hash(project.development_dir / corpus / f"{split}.jsonl", f"{corpus}/{split}")
        if actual != hashes[split]:
            raise PreflightError(f"Partition hash mismatch for {corpus}/{split}")
    return {
        "manifest_sha256": digest,
        "partition_sha256": {split: hashes[split] for split in splits},
        "rows_sha256": {split: rows[split] for split in splits},
    }


def model_revisions(specs: list[RunSpec]) -> dict:
    models = {}
    for spec in specs:
        if not spec.is_transformer or spec.model in models:
            continue
        model, revision = spec.settings["model"], spec.settings["revision"]
        if not REVISION.fullmatch(revision or ""):
            raise PreflightError(f"Official model {spec.model} needs a pinned 40-character revision")
        record = {"name": model, "revision": revision}
        local = Path(model)
        if local.is_dir():
            record["files_sha256"] = {
                path.relative_to(local).as_posix(): file_sha256(path)
                for path in sorted(local.rglob("*"))
                if path.is_file()
            }
        models[spec.model] = record
    return models


def snapshot(project: Project, config_path: Path, specs: list[RunSpec]) -> dict:
    internal = {spec.corpus for spec in specs}
    return {
        "version": 1,
        "config_sha256": required_hash(config_path, "campaign configuration"),
        "corpora_config_sha256": required_hash(project.corpora_config, "corpora configuration"),
        "corpora_sha256": {
            corpus: corpus_snapshot(project, corpus, corpus in internal, True) for corpus in used_corpora(specs)
        },
        "uv_lock_sha256": required_hash(project.uv_lock, "uv.lock"),
        "containerfile_sha256": required_hash(project.containerfile, "Containerfile"),
        "pyproject_sha256": required_hash(project.root / "pyproject.toml", "pyproject.toml"),
        "sources_sha256": source_hashes(project.root, project.source_dir),
        "versions": library_versions(),
        "models": model_revisions(specs),
        "encoder": encoder_identity(),
    }


def check_tree(project: Project) -> None:
    changed = changed_paths(project.root)
    if changed is None:
        raise PreflightError("Git status is not available")
    allowed = tuple(
        relative_to_root(project.root, path) + "/" for path in (project.official_dir, project.supplementary_dir)
    )
    dirty = [path for path in changed if not path.startswith(allowed)]
    if dirty:
        raise PreflightError(f"Git tree is not clean: {', '.join(dirty[:5])}")


def check_git(project: Project) -> str:
    branch = git(project.root, "symbolic-ref", "--quiet", "--short", "HEAD")
    if branch.returncode or branch.stdout.strip() != b"main":
        raise PreflightError("Official runs require branch main")
    commit = current_commit(project.root)
    remote = git(project.root, "rev-parse", "--verify", "refs/remotes/origin/main")
    if not commit or remote.returncode or remote.stdout.decode().strip() != commit:
        raise PreflightError("HEAD does not equal refs/remotes/origin/main")
    return commit


def committed_document(project: Project, commit: str, path: Path, description: str) -> tuple[dict, str]:
    content = document_bytes(path, description)
    relative = relative_to_root(project.root, path)
    committed = git(project.root, "show", f"{commit}:{relative}")
    if committed.returncode or committed.stdout != content:
        raise PreflightError(f"{description} is not committed: {path.name}")
    document = parse_document(content, path, description)
    return document, bytes_sha256(content)


def test_sources(project: Project) -> str:
    return value_sha256(source_hashes(project.root, project.root / "tests"))


def check_test_report(project: Project, commit: str, snapshot: dict) -> None:
    path = project.artifacts_dir / "test-report.json"
    report = parse_document(document_bytes(path, "Test report"), path, "Test report")
    if report.get("commit") != commit:
        raise PreflightError("Test report commit does not match HEAD")
    if report.get("source_sha256") != value_sha256(snapshot["sources_sha256"]):
        raise PreflightError("Test report source hash does not match")
    if report.get("tests_sha256") != test_sources(project):
        raise PreflightError("Test report suite hash does not match")
    if type(report.get("exit_code")) is not int or report["exit_code"] != 0:
        raise PreflightError("Test report shows a failing suite")


def verify(project: Project, config: Path, specs: list[RunSpec]) -> tuple[str, str, dict, dict]:
    commit = check_git(project)
    locked, lock_sha256 = committed_document(project, commit, lock_path(config), "Frozen lock")
    document, manifest_sha256 = committed_document(project, commit, manifest_path(config), "Fit manifest")
    check_tree(project)
    if locked.get("manifest_sha256") != manifest_sha256:
        raise PreflightError("Frozen lock and fit manifest hash do not match")
    frozen_commit = locked.get("freeze_commit")
    if (
        not isinstance(frozen_commit, str)
        or not REVISION.fullmatch(frozen_commit)
        or git(project.root, "merge-base", "--is-ancestor", frozen_commit, commit).returncode
    ):
        raise PreflightError("Freeze commit is not an ancestor of HEAD")
    actual = snapshot(project, config, specs)
    for name, value in actual.items():
        if locked.get(name) != value:
            raise PreflightError(f"Frozen {name} differs from the current value")
    try:
        records = frozen_records(document)
        if value_sha256(document) != value_sha256(manifest(specs, locked, records)) or locked.get(
            "pair_artifacts"
        ) != pairs_by_fit(records):
            raise PreflightError("Fit manifest does not match the resolved campaign")
        check_prepared(project.pair_store, locked["pair_artifacts"])
    except (KeyError, TypeError) as error:
        raise PreflightError("Invalid fit manifest structure") from error
    check_test_report(project, commit, actual)
    return commit, lock_sha256, locked, document

import subprocess
import sys

from pair_aware.experiments.gitstate import current_commit
from pair_aware.experiments.hashing import source_hashes, value_sha256
from pair_aware.experiments.preflight import test_sources
from pair_aware.experiments.project import Project, default_project
from pair_aware.results.atomic import write_atomic
from pair_aware.results.writer import encode_json


def report_identity(project: Project) -> dict:
    return {
        "version": 1,
        "commit": current_commit(project.root),
        "source_sha256": value_sha256(source_hashes(project.root, project.source_dir)),
        "tests_sha256": test_sources(project),
    }


def main(project: Project | None = None) -> int:
    project = project or default_project()
    identity = report_identity(project)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=project.root, check=False)
    code = result.returncode if report_identity(project) == identity else 1
    write_atomic(project.artifacts_dir / "test-report.json", encode_json({**identity, "exit_code": code}).encode())
    return code


if __name__ == "__main__":
    raise SystemExit(main())

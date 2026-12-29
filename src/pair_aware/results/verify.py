import argparse
import json
import math
from pathlib import Path

from pair_aware.evaluation import evaluate
from pair_aware.results.layout import FITTED, relative_run_path
from pair_aware.results.loader import Run, load_runs

TOLERANCE = 1e-9


def same_value(stored: object, expected: float) -> bool:
    if not isinstance(stored, (int, float)):
        return False
    return math.isclose(stored, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def compare_metrics(stored: dict, expected: dict, prefix: str) -> list[str]:
    problems = [f"{prefix}{name} is missing" for name in sorted(set(expected) - set(stored))]
    problems += [f"{prefix}{name} cannot be recomputed" for name in sorted(set(stored) - set(expected))]
    problems += [
        f"{prefix}{name} is {stored[name]}, recomputed {expected[name]}"
        for name in sorted(set(stored) & set(expected))
        if not same_value(stored[name], expected[name])
    ]
    return problems


def metric_problems(run: Run) -> list[str]:
    stored = {name: value for name, value in run.metrics.items() if name != FITTED}
    try:
        problems = compare_metrics(stored, evaluate(run.predictions), "")
        if FITTED in run.metrics:
            fitted = dict(run.metrics[FITTED])
            threshold = fitted.pop("threshold")
            problems += compare_metrics(fitted, evaluate(run.predictions, threshold), f"{FITTED}.")
    except (ValueError, KeyError, TypeError) as error:
        return [f"metrics cannot be verified: {error}"]
    return problems


def test_signature(run: Run) -> list[tuple]:
    columns = run.predictions[["example_id", "pair_id", "label"]]
    return sorted(columns.itertuples(index=False, name=None))


def consistency_problems(runs: list[Run]) -> list[str]:
    references: dict[tuple, tuple] = {}
    problems = []
    for run in runs:
        key = (run.identity["corpus"], run.identity["language"])
        signature = test_signature(run)
        path, expected = references.setdefault(key, (run.path, signature))
        if signature != expected:
            problems.append(f"{run.path}: test ids or labels differ from {path}")
    return problems


def missing_runs(runs: list[Run], expected: list[dict]) -> list[str]:
    present = {relative_run_path(run.identity) for run in runs}
    wanted = [relative_run_path(identity) for identity in expected]
    return [str(path) for path in wanted if path not in present]


def verify_runs(root: Path, expected: list[dict] | None = None) -> dict:
    runs, incomplete = load_runs(root)
    problems = [f"{run.path}: {problem}" for run in runs for problem in metric_problems(run)]
    problems += consistency_problems(runs)
    missing = missing_runs(runs, expected or [])
    return {
        "n_runs": len(runs),
        "problems": problems,
        "missing": missing,
        "incomplete": [str(path) for path in incomplete],
        "ok": bool(runs) and not (problems or missing or incomplete),
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m pair_aware.results.verify")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected", type=Path)
    options = parser.parse_args(arguments)
    expected = json.loads(options.expected.read_text(encoding="utf-8")) if options.expected else None
    report = verify_runs(options.root, expected)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()

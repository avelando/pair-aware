import argparse
from pathlib import Path

from pair_aware.experiments.matrix import RunSpec

FILTERS = ("corpus", "model", "strategy", "loss", "seed")


def base_parser(program: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"python -m pair_aware.experiments.{program}")
    parser.add_argument("--config", type=Path, required=True)
    return parser


def add_filters(parser: argparse.ArgumentParser, names: tuple[str, ...] = FILTERS) -> None:
    for name in names:
        parser.add_argument(f"--{name}", type=int if name == "seed" else str)


def matches(spec: RunSpec, options: argparse.Namespace) -> bool:
    chosen = {name: getattr(options, name, None) for name in FILTERS}
    return all(value is None or getattr(spec, name) == value for name, value in chosen.items())

from datetime import timedelta
from statistics import fmean

from pair_aware.experiments.matrix import RunSpec


class Progress:
    def __init__(self, specs: list[RunSpec]):
        self.total = len(specs)
        self.done = 0
        self.remaining = [(spec.corpus, spec.model) for spec in specs]
        self.durations: dict[tuple, list[float]] = {}

    def record(self, spec: RunSpec, seconds: float | None) -> None:
        if seconds is not None:
            self.durations.setdefault((spec.corpus, spec.model), []).append(seconds)

    def eta(self) -> str:
        known = [fmean(self.durations[key]) for key in self.remaining if key in self.durations]
        unknown = len(self.remaining) - len(known)
        text = str(timedelta(seconds=round(sum(known))))
        return f"{text} (+{unknown} runs without estimate)" if unknown else text

    def report(self, spec: RunSpec, status: str) -> None:
        self.done += 1
        self.remaining.remove((spec.corpus, spec.model))
        identity = "/".join(str(value) for value in spec.identity().values())
        print(f"{self.done}/{self.total} {status} {identity} eta={self.eta()}", flush=True)

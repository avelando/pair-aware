import argparse

import pandas as pd

from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.signals import exclusive_markers, length_summary, surface_signals
from pair_aware.data.storage import write_report
from pair_aware.data.text import loose_key
from pair_aware.paths import ARTIFACTS_DIR
from pair_aware.schema import load_development


def member_similarity(frame: pd.DataFrame) -> dict:
    ordered = frame.sort_values(["pair_id", "label"])
    words = [set(loose_key(text).split()) for text in ordered["text"]]
    overlap = [len(left & right) / len(left | right) for left, right in zip(words[::2], words[1::2]) if left | right]
    series = pd.Series(overlap, dtype=float)
    return {
        "word_jaccard_mean": round(float(series.mean()), 4) if not series.empty else None,
        "word_jaccard_median": round(float(series.median()), 4) if not series.empty else None,
    }


def analyse(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {}
    return {
        "pair_member_similarity": member_similarity(frame),
        "words_per_class": {name: length_summary(part["text"]) for name, part in frame.groupby("label_name")},
        "surface_signals": surface_signals(frame),
        "exclusive_markers": exclusive_markers(frame),
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.analysis")
    parser.add_argument("--corpus", default="all")
    options = parser.parse_args(arguments)
    for corpus in selected_corpora(load_config(), options.corpus):
        train, validation = load_development(corpus)
        frame = pd.concat([train, validation], ignore_index=True)
        report = {
            "corpus": corpus,
            "rows": {"train": len(train), "validation": len(validation)},
            "development": analyse(frame),
        }
        write_report(ARTIFACTS_DIR / "diagnostics" / "analysis" / f"{corpus}.json", report)
        print(corpus, len(frame), "development examples", flush=True)


if __name__ == "__main__":
    main()

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pair_aware.data.text import text_key
from pair_aware.schema import NEGATIVE, POSITIVE

URL = re.compile(r"https?://|www\.|\.com\b", re.IGNORECASE)
MENTION = re.compile(r"(?<!\w)[@#]\w+")
CAPITALS = re.compile(r"\b[A-ZÀ-Þ]{3,}\b")
MARKER_SHARE = 0.02
MARKER_LIMIT = 15
NGRAM_SIZES = (1, 2, 3)

SURFACE_FEATURES = {
    "word_count": lambda text: len(text.split()),
    "character_count": len,
    "has_url": lambda text: bool(URL.search(text)),
    "has_mention_or_hashtag": lambda text: bool(MENTION.search(text)),
    "has_capitalised_word": lambda text: bool(CAPITALS.search(text)),
    "starts_lowercase": lambda text: text[:1].islower(),
    "has_uppercase": lambda text: text != text.lower(),
    "has_non_ascii_letter": lambda text: any(c.isalpha() and not c.isascii() for c in text),
    "ends_with_punctuation": lambda text: text.rstrip("\"'”’)")[-1:] in set(".!?…"),
    "has_exclamation": lambda text: "!" in text,
    "has_quote": lambda text: any(mark in text for mark in "\"“”"),
}


def length_summary(texts: pd.Series) -> dict:
    lengths = texts.str.split().str.len().to_numpy()
    if not len(lengths):
        return {}
    quartiles = np.percentile(lengths, [25, 50, 75])
    return {
        "mean": round(float(lengths.mean()), 2),
        "min": int(lengths.min()),
        "p25": float(quartiles[0]),
        "median": float(quartiles[1]),
        "p75": float(quartiles[2]),
        "max": int(lengths.max()),
    }


def surface_signals(frame: pd.DataFrame) -> dict:
    labels = frame["label"].to_numpy()
    report = {}
    for name, feature in SURFACE_FEATURES.items():
        values = np.array([float(feature(text)) for text in frame["text"]])
        report[name] = {
            "roc_auc": round(float(roc_auc_score(labels, values)), 4),
            "mean_positive": round(float(values[labels == POSITIVE].mean()), 4),
            "mean_negative": round(float(values[labels == NEGATIVE].mean()), 4),
        }
    return report


def ngrams(text: str) -> set[str]:
    words = text_key(text).split()
    return {
        " ".join(words[start : start + size])
        for size in NGRAM_SIZES
        for start in range(len(words) - size + 1)
    }


def document_frequency(texts: pd.Series) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        counts.update(ngrams(text))
    return counts


def exclusive_markers(frame: pd.DataFrame) -> dict:
    texts = {
        label: frame[frame["label"] == label]["text"] for label in (POSITIVE, NEGATIVE)
    }
    counts = {label: document_frequency(part) for label, part in texts.items()}
    report = {}
    for label, other, name in (
        (POSITIVE, NEGATIVE, "positive_only"),
        (NEGATIVE, POSITIVE, "negative_only"),
    ):
        minimum = max(5, MARKER_SHARE * len(texts[label]))
        found = [
            (marker, count)
            for marker, count in counts[label].items()
            if count >= minimum and marker not in counts[other]
        ]
        found.sort(key=lambda item: (-item[1], item[0]))
        report[name] = [
            {"text": marker, "share": round(count / len(texts[label]), 4)}
            for marker, count in found[:MARKER_LIMIT]
        ]
    return report

import re

import numpy as np
import pandas as pd

WORD = re.compile(r"\w+")
SENTENCE_END = re.compile(r"[.!?…]+(?:\s|$)")
REPEATED = re.compile(r"([^\w\s])\1+")
QUOTES = "\"“”'‘’«»"
COMMON_PUNCTUATION = set(".,!?…:;-–—()") | set(QUOTES)

FEATURE_GROUPS = {
    "length": ("characters", "words", "sentences", "mean_word_length"),
    "punctuation": (
        "periods",
        "commas",
        "exclamations",
        "questions",
        "quotes",
        "other_punctuation",
        "repeated_punctuation",
        "ends_with_period",
        "ends_with_exclamation_or_question",
        "ends_without_punctuation",
    ),
    "capitalization": ("uppercase_share", "capitalized_words", "uppercase_words", "starts_uppercase"),
    "characters": ("digit_share", "non_ascii_letter_share", "special_share", "distinct_words_share"),
}
FEATURES = tuple(name for names in FEATURE_GROUPS.values() for name in names)


def share(count: float, total: float) -> float:
    return count / total if total else 0.0


def surface_features(text: str) -> dict[str, float]:
    words = WORD.findall(text)
    letters = [character for character in text if character.isalpha()]
    marks = [character for character in text if not character.isalnum() and not character.isspace()]
    ending = text.rstrip(QUOTES + ") ")[-1:]
    size, count = len(text), len(words)
    return {
        "characters": size,
        "words": count,
        "sentences": len(SENTENCE_END.findall(text)),
        "mean_word_length": share(sum(map(len, words)), count),
        "periods": share(marks.count("."), count),
        "commas": share(marks.count(","), count),
        "exclamations": share(marks.count("!"), count),
        "questions": share(marks.count("?"), count),
        "quotes": share(sum(mark in QUOTES for mark in marks), count),
        "other_punctuation": share(sum(mark in ":;-–—()…" for mark in marks), count),
        "repeated_punctuation": share(len(REPEATED.findall(text)), count),
        "ends_with_period": float(ending == "."),
        "ends_with_exclamation_or_question": float(ending in set("!?")),
        "ends_without_punctuation": float(ending not in set(".!?…")),
        "uppercase_share": share(sum(map(str.isupper, letters)), len(letters)),
        "capitalized_words": share(sum(word[0].isupper() for word in words), count),
        "uppercase_words": share(sum(len(word) > 1 and word.isupper() for word in words), count),
        "starts_uppercase": float(text[:1].isupper()),
        "digit_share": share(sum(map(str.isdigit, text)), size),
        "non_ascii_letter_share": share(sum(not letter.isascii() for letter in letters), len(letters)),
        "special_share": share(sum(mark not in COMMON_PUNCTUATION for mark in marks), size),
        "distinct_words_share": share(len({word.casefold() for word in words}), count),
    }


def feature_table(texts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([surface_features(text) for text in texts], columns=list(FEATURES), index=texts.index).astype(
        np.float64
    )

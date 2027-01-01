import argparse
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from pair_aware.baselines.features import build_vectorizer
from pair_aware.baselines.parameters import DEFAULTS
from pair_aware.data.config import load_config
from pair_aware.data.storage import write_report
from pair_aware.data.text import model_input
from pair_aware.models.registry import REVISIONS
from pair_aware.paths import ARTIFACTS_DIR
from pair_aware.schema import NEGATIVE, POSITIVE, load_development, require_split

MULTILINGUAL = ("google-bert/bert-base-multilingual-cased", "microsoft/mdeberta-v3-base")
PORTUGUESE = ("neuralmind/bert-base-portuguese-cased",)
ENGLISH = ("google-bert/bert-base-uncased",)
PROFILES = {
    "puntuguese": (128, PORTUGUESE + ("neuralmind/bert-large-portuguese-cased",) + MULTILINGUAL),
    "fakebr": (512, PORTUGUESE + MULTILINGUAL),
    "imdb_cad": (512, ENGLISH + MULTILINGUAL),
    "paradetox": (128, ENGLISH + MULTILINGUAL),
    "multiblimp_pt": (128, PORTUGUESE + ("neuralmind/bert-large-portuguese-cased",)),
    "porsimplessent": (128, PORTUGUESE + ("neuralmind/bert-large-portuguese-cased",)),
}
TOKENIZER_BATCH_SIZE = 128


@dataclass(frozen=True)
class TokenizerSetting:
    name: str
    revision: str
    max_length: int


def pair_indices(frame: pd.DataFrame) -> list[tuple[int, int]]:
    pairs = frame.groupby("pair_id", sort=False).indices
    return [(int(indices[0]), int(indices[1])) for indices in pairs.values() if len(indices) == 2]


def collisions(frame: pd.DataFrame, keys: Sequence[Hashable]) -> dict[str, int]:
    positive = Counter(key for key, label in zip(keys, frame["label"]) if label == POSITIVE)
    negative = Counter(key for key, label in zip(keys, frame["label"]) if label == NEGATIVE)
    return {
        "opposite_class_collisions": sum(count * negative[key] for key, count in positive.items()),
        "real_pair_collisions": sum(keys[left] == keys[right] for left, right in pair_indices(frame)),
    }


def token_metrics(frame: pd.DataFrame, keys: list[tuple[int, ...]], lost: list[int]) -> dict:
    partners = pair_indices(frame)
    truncated = sum(count > 0 for count in lost)
    truncated_pairs = sum(lost[left] > 0 or lost[right] > 0 for left, right in partners)
    return {
        "texts": len(frame),
        "pairs": len(partners),
        "truncated_texts": truncated,
        "truncated_text_share": truncated / len(frame) if len(frame) else 0.0,
        "truncated_pairs": truncated_pairs,
        "truncated_pair_share": truncated_pairs / len(partners) if partners else 0.0,
        "tokens_lost": sum(lost),
        **collisions(frame, keys),
    }


def token_sequences(
    tokenizer: PreTrainedTokenizerBase, texts: list[str], max_length: int
) -> tuple[list[tuple[int, ...]], list[int]]:
    keys: list[tuple[int, ...]] = []
    lost: list[int] = []
    for start in range(0, len(texts), TOKENIZER_BATCH_SIZE):
        batch = texts[start : start + TOKENIZER_BATCH_SIZE]
        full = tokenizer(batch, truncation=False, verbose=False)["input_ids"]
        truncated = tokenizer(batch, truncation=True, max_length=max_length)["input_ids"]
        keys.extend(tuple(ids) for ids in truncated)
        lost.extend(len(before) - len(after) for before, after in zip(full, truncated))
    return keys, lost


def tokenizer_report(frame: pd.DataFrame, texts: list[str], n_train: int, setting: TokenizerSetting) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(setting.name, revision=setting.revision, local_files_only=True)
    keys, lost = token_sequences(tokenizer, texts, setting.max_length)
    return {
        **asdict(setting),
        "development": token_metrics(frame, keys, lost),
        "train": token_metrics(frame.iloc[:n_train], keys[:n_train], lost[:n_train]),
        "validation": token_metrics(frame.iloc[n_train:], keys[n_train:], lost[n_train:]),
    }


def vector_keys(matrix: csr_matrix) -> list[tuple[bytes, bytes]]:
    matrix.sort_indices()
    matrix.eliminate_zeros()
    return [
        (matrix.indices[a:b].tobytes(), matrix.data[a:b].tobytes())
        for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:])
    ]


def tfidf_report(
    frame: pd.DataFrame, texts: list[str], n_train: int, ngrams: tuple[int, int], stop_words: str, lowercase: bool
) -> dict:
    params = {**DEFAULTS, "ngram_range": ngrams, "stop_words": stop_words}
    vectorizer = build_vectorizer(frame.iloc[:n_train], params).set_params(lowercase=lowercase)
    settings = {
        "ngram_range": ngrams,
        "stop_words": stop_words,
        "lowercase": lowercase,
        "min_df": params["min_df"],
        "sublinear_tf": params["sublinear_tf"],
    }
    try:
        train = vectorizer.fit_transform(texts[:n_train])
    except ValueError as error:
        if "empty vocabulary" not in str(error):
            raise
        return {**settings, "status": "empty_training_vocabulary"}
    validation = vectorizer.transform(texts[n_train:]) if len(texts) > n_train else csr_matrix((0, train.shape[1]))
    train_keys, validation_keys = vector_keys(train), vector_keys(validation)
    return {
        **settings,
        "status": "ok",
        "development": collisions(frame, train_keys + validation_keys),
        "train": collisions(frame.iloc[:n_train], train_keys),
        "validation": collisions(frame.iloc[n_train:], validation_keys),
        "empty_validation_vectors": int(np.count_nonzero(np.diff(validation.indptr) == 0)),
    }


def diagnose(
    train: pd.DataFrame, validation: pd.DataFrame, lowercase: bool, tokenizers: list[TokenizerSetting]
) -> dict:
    require_split(train, "train")
    require_split(validation, "validation")
    if train.empty:
        raise ValueError("Representation diagnostics need training examples")
    frame = pd.concat([train, validation], ignore_index=True)
    texts = frame["text"].map(lambda text: model_input(text, lowercase)).tolist()
    return {
        "rows": {"train": len(train), "validation": len(validation)},
        "lowercase_input": lowercase,
        "tokenizers": [tokenizer_report(frame, texts, len(train), setting) for setting in tokenizers],
        "tfidf": [
            tfidf_report(frame, texts, len(train), ngrams, stop_words, vectorizer_lowercase)
            for ngrams, stop_words, vectorizer_lowercase in product(((1, 1), (1, 2)), ("corpus", "none"), (False, True))
        ],
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pair_aware.data.representation")
    config = load_config()["corpora"]
    parser.add_argument("--corpus", required=True, choices=config)
    parser.add_argument("--tokenizer", nargs=3, action="append", metavar=("NAME", "REVISION", "MAX_LENGTH"))
    options = parser.parse_args(arguments)
    corpus = options.corpus
    raw_settings = options.tokenizer
    if raw_settings is None:
        length, models = PROFILES.get(corpus, (0, ()))
        raw_settings = [(name, REVISIONS[name], str(length)) for name in models]
    try:
        tokenizers = [TokenizerSetting(name, revision, int(length)) for name, revision, length in raw_settings]
        if any(setting.max_length < 1 for setting in tokenizers):
            raise ValueError
    except ValueError:
        parser.error("Tokenizer max lengths must be positive integers")
    train, validation = load_development(corpus)
    report = {"corpus": corpus, **diagnose(train, validation, config[corpus].get("lowercase_input", False), tokenizers)}
    write_report(ARTIFACTS_DIR / "diagnostics" / "representation" / f"{corpus}.json", report)
    print(corpus, len(train) + len(validation), "development examples", flush=True)


if __name__ == "__main__":
    main()

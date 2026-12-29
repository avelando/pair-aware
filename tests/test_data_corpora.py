import json

import pytest

from pair_aware.data.config import corpus_names, load_config
from pair_aware.data.download import file_sha256
from pair_aware.data.text import text_key
from pair_aware.paths import PROCESSED_DIR
from pair_aware.schema import PAIR_TYPES, SPLITS, load_corpus

pytestmark = pytest.mark.corpora

CONFIG = load_config()


@pytest.fixture(params=corpus_names(CONFIG))
def corpus(request):
    if not (PROCESSED_DIR / request.param / "examples.jsonl").exists():
        pytest.skip(f"{request.param} is not prepared")
    return request.param


def test_processed_file_matches_manifest(corpus):
    directory = PROCESSED_DIR / corpus
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert file_sha256(directory / "examples.jsonl") == manifest["processed_sha256"]
    assert len(load_corpus(corpus)) == 2 * manifest["kept_pairs"]


def test_pairs_groups_and_texts_respect_invariants(corpus):
    frame = load_corpus(corpus)
    assert frame["example_id"].is_unique
    assert set(frame["split"]) <= set(SPLITS)
    assert set(frame["pair_type"]) <= set(PAIR_TYPES)
    pairs = frame.groupby("pair_id")["label"].agg(["size", "sum"])
    assert (pairs["size"] == 2).all() and (pairs["sum"] == 1).all()
    assert (frame.groupby("pair_id")["split"].nunique() == 1).all()
    assert (frame.groupby("group_id")["split"].nunique() == 1).all()
    keys = frame["text"].map(text_key)
    assert keys.is_unique

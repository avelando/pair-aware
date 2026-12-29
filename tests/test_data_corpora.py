import json

import pandas as pd
import pytest

from pair_aware.data.config import corpus_names, load_config
from pair_aware.data.download import file_sha256
from pair_aware.data.storage import partition_path, read_examples
from pair_aware.data.text import loose_key, model_input
from pair_aware.paths import MANIFEST_DIR
from pair_aware.schema import PAIR_TYPES, SPLITS, load_development

pytestmark = pytest.mark.corpora

CONFIG = load_config()


@pytest.fixture(params=corpus_names(CONFIG))
def corpus(request):
    if not (MANIFEST_DIR / f"{request.param}.json").exists():
        pytest.skip(f"{request.param} is not prepared")
    return request.param


def test_partition_files_match_manifest(corpus):
    manifest = json.loads((MANIFEST_DIR / f"{corpus}.json").read_text(encoding="utf-8"))
    train, validation = load_development(corpus)
    test = read_examples(partition_path(corpus, "test"))
    assert len(train) + len(validation) + len(test) == 2 * manifest["kept_pairs"]
    for split, frame in zip(SPLITS, (train, validation, test)):
        assert (frame["split"] == split).all()
        assert file_sha256(partition_path(corpus, split)) == manifest["partition_sha256"][split]


def test_pairs_groups_and_texts_respect_invariants(corpus):
    frame = pd.concat([read_examples(partition_path(corpus, split)) for split in SPLITS], ignore_index=True)
    assert frame["example_id"].is_unique
    assert set(frame["split"]) <= set(SPLITS)
    assert set(frame["pair_type"]) <= set(PAIR_TYPES)
    pairs = frame.groupby("pair_id")["label"].agg(["size", "sum"])
    assert (pairs["size"] == 2).all() and (pairs["sum"] == 1).all()
    assert (frame.groupby("pair_id")["split"].nunique() == 1).all()
    assert (frame.groupby("group_id")["split"].nunique() == 1).all()
    lowercase = CONFIG["corpora"][corpus].get("lowercase_input", False)
    inputs = frame["text"].map(lambda text: model_input(text, lowercase))
    assert not pd.DataFrame({"input": inputs, "split": frame["split"]}).duplicated().any()
    assert (frame.groupby(frame["text"].map(loose_key))["split"].nunique() == 1).all()

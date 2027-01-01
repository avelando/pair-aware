import json

import pandas as pd
import pytest

from pair_aware.data import storage, variant
from pair_aware.data.config import known_corpora, load_config
from pair_aware.data.storage import read_examples, write_examples
from pair_aware.schema import SPLITS, Example, rows_signature

VARIANTS = load_config()["variants"]
RULES = VARIANTS["fakebr_neutralized"]["neutralize"]
UNPUNCTUATED = VARIANTS["fakebr_unpunctuated"]["neutralize"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Ele disse: "Basta!!!" E saiu...', "ele disse: basta! e saiu"),
        ("Copo d'água, por R$ 3,50; fim?", "copo d'água, por r$ 3,50; fim"),
        ("Um. Dois. ‘Três’ e não entre", "um. dois. três e não entre"),
        ("O PT-RS venceu… ou não!? ", "o pt-rs venceu. ou não"),
    ],
)
def test_rules_change_only_the_intended_marks(text, expected):
    assert variant.neutralize(text, RULES) == expected
    assert variant.neutralize(expected, RULES) == expected


def test_unpunctuated_variant_keeps_only_words_and_goes_beyond_the_other_rules():
    text = "Ele disse: “Copo d'água, por R$ 3,50!!!” O_K… fim?"
    result = variant.neutralize(text, UNPUNCTUATED)
    assert result == "ele disse copo d água por r 3 50 o k fim"
    assert variant.neutralize(variant.neutralize(text, RULES), UNPUNCTUATED) == result


def test_words_and_sentence_marks_are_kept():
    text = "A Câmara aprovou, por 10 a 2, a lei. O texto segue; falta sanção: veja"
    assert variant.neutralize(text, RULES) == text.lower()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DEVELOPMENT_DIR", tmp_path / "development")
    monkeypatch.setattr(storage, "EVALUATION_DIR", tmp_path / "evaluation")
    hashes, rows = {}, {}
    for split in SPLITS:
        examples = [
            Example(
                f"{split}{n}.{y}", "fakebr", "pt", "", f"{split}{n}", f"g{n}", "topic", f"Texto {n}{y}.", y, "x", split
            )
            for n in range(3)
            for y in (1, 0)
        ]
        path = storage.partition_path("fakebr", split)
        write_examples(examples, path)
        hashes[split] = variant.file_sha256(path)
        rows[split] = rows_signature(pd.DataFrame([vars(example) for example in examples]))
    (tmp_path / "fakebr.json").write_text(
        json.dumps({"corpus": "fakebr", "partition_sha256": hashes, "rows_sha256": rows})
    )
    return tmp_path


def test_variant_keeps_ids_partitions_groups_and_labels(corpus):
    entry = {"variant_of": "fakebr", "neutralize": RULES}
    manifest = variant.build("fakebr_neutralized", entry, corpus)
    for split in SPLITS:
        original, changed = (
            read_examples(storage.partition_path(name, split)) for name in ("fakebr", "fakebr_neutralized")
        )
        same = original.columns.difference(["text", "corpus"])
        pd.testing.assert_frame_equal(original[same], changed[same])
        assert changed["text"].tolist() == [text.lower().rstrip(".") for text in original["text"]]
    assert manifest["changed_texts"] == dict.fromkeys(SPLITS, 6)
    assert json.loads((corpus / "fakebr_neutralized.json").read_text()) == manifest


def test_variant_refuses_a_changed_source(corpus):
    path = storage.partition_path("fakebr", "train")
    path.write_text(path.read_text().replace("Texto 0", "Texto 9"))
    with pytest.raises(ValueError, match="differs from its manifest"):
        variant.build("fakebr_neutralized", {"variant_of": "fakebr", "neutralize": RULES}, corpus)


def test_variants_inherit_the_settings_of_their_corpus():
    config = load_config()
    known = known_corpora(config)
    assert known["fakebr_neutralized"]["language"] == config["corpora"]["fakebr"]["language"]
    assert "fakebr_neutralized" not in config["corpora"]


def half_frame():
    rows = []
    for number in range(40):
        filler = " ".join(f"w{number}x{i}" for i in range(4 + number // 10 * 10))
        edits = " ".join(f"e{i}" for i in range(1 + number % 10))
        for label, text in ((1, filler), (0, f"{filler} {edits}")):
            rows.append(
                {"pair_id": f"p{number}", "group_id": f"g{number // 2}", "label": label, "text": text, "split": "train"}
            )
    return pd.DataFrame(rows)


def test_training_halves_split_groups_by_edit_size_at_equal_length():
    frame = half_frame()
    closest, farthest = (variant.training_half(frame, half) for half in variant.HALVES)
    assert closest | farthest == set(frame["group_id"]) and not closest & farthest
    assert abs(len(closest) - len(farthest)) <= 4
    numbers = {name: sorted(int(group[1:]) for group in found) for name, found in (("c", closest), ("f", farthest))}
    for quarter in range(4):
        inside = {name: [n % 5 for n in found if n // 5 == quarter] for name, found in numbers.items()}
        assert max(inside["c"]) < min(inside["f"])
    shuffled = frame.sample(frac=1, random_state=1)
    assert variant.training_half(shuffled, "closest") == closest
    with pytest.raises(ValueError, match="Unknown half"):
        variant.training_half(frame, "middle")


def test_half_variant_changes_only_the_training_partition(corpus):
    frame = half_frame()
    examples = [
        Example(
            f"{row.pair_id}.{row.label}",
            "fakebr",
            "pt",
            "",
            row.pair_id,
            row.group_id,
            "topic",
            row.text,
            row.label,
            "x",
            "train",
        )
        for row in frame.itertuples()
    ]
    path = storage.partition_path("fakebr", "train")
    write_examples(examples, path)
    manifest_path = corpus / "fakebr.json"
    original = json.loads(manifest_path.read_text()) | {"kept_pairs": 46, "grouping": {"groups": 26}}
    original["partition_sha256"]["train"] = variant.file_sha256(path)
    original["rows_sha256"]["train"] = rows_signature(pd.DataFrame([vars(example) for example in examples]))
    manifest_path.write_text(json.dumps(original))
    built = {
        half: variant.build(f"fakebr_{half}", {"variant_of": "fakebr", "training_half": half}, corpus)
        for half in variant.HALVES
    }
    ids = {half: set(read_examples(storage.partition_path(f"fakebr_{half}", "train"))["example_id"]) for half in built}
    complete = set(read_examples(storage.partition_path("fakebr", "train"))["example_id"])
    assert ids["closest"] | ids["farthest"] == complete and not ids["closest"] & ids["farthest"]
    for half, manifest in built.items():
        assert manifest["kept_pairs"] == 6 + len(ids[half]) // 2
        assert manifest["source_kept_pairs"] == 46 and "grouping" not in manifest
        for split in ("validation", "test"):
            assert manifest["rows_sha256"][split] == original["rows_sha256"][split]

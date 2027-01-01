import io
import json
import tarfile

import pytest

from pair_aware.data.config import load_config, selected_corpora
from pair_aware.data.download import ensure_file, extract_members, tree_sha256
from pair_aware.data.prepare import assign_groups
from pair_aware.data.readers import READERS, source_documents
from pair_aware.data.records import Member, RawPair
from pair_aware.data.text import clean_text, loose_key, model_input
from pair_aware.schema import NEGATIVE, POSITIVE


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_clean_text_applies_only_the_recorded_normalization():
    assert clean_text("Cafe\u0301<br /><BR>  now\r\n\tthen ") == "Café now then"
    assert clean_text("A <b>tag</b> stays") == "A <b>tag</b> stays"


def test_loose_key_ignores_case_space_and_punctuation():
    assert loose_key("Hello,   World!") == loose_key("hello world")
    assert loose_key(":)") == ":)"
    assert model_input(" Hello, <br> World!", False) == "Hello, World!"
    assert model_input(" Hello, <br> World!", True) == "hello, world!"


def test_puntuguese_pairs_and_varieties(tmp_path):
    rows = [
        {"id": "4.1.H", "text": "a", "label": 1},
        {"id": "5.2.N", "text": "c", "label": 0},
        {"id": "4.1.N", "text": "b", "label": 0},
        {"id": "5.2.H", "text": "d", "label": 1},
    ]
    content = "".join(json.dumps(row) + "\n" for row in rows)
    for split in ("train", "validation", "test"):
        write(tmp_path / f"{split}.jsonl", content)
    pairs = READERS["puntuguese"](tmp_path, {"pt_pt_sources": ["4"]})
    assert len(pairs) == 6
    assert [pair.positive.variety for pair in pairs[:2]] == ["pt-PT", "pt-BR"]
    assert pairs[0].positive.text == "a" and pairs[0].negative.text == "b"


def test_fakebr_aligns_files_by_number(tmp_path):
    for number in (2, 10):
        for side in ("fake", "true"):
            write(tmp_path / f"size_normalized_texts/{side}/{number}.txt", f"{side}{number}")
    pairs = READERS["fakebr"](tmp_path, {"variety": "pt-BR"})
    assert [pair.key for pair in pairs] == ["2", "10"]
    assert pairs[1].positive.text == "fake10"
    assert pairs[1].negative.text == "true10"


def test_faketruebr_reads_quoted_newlines(tmp_path):
    write(
        tmp_path / "FakeTrueBr_corpus.csv",
        'title_fake,fake,link_f,true,link_t\nt,"one\ntwo, ""three""",u,four,v\n',
    )
    [pair] = READERS["faketruebr"](tmp_path, {"variety": "pt-BR"})
    assert pair.positive.text == 'one\ntwo, "three"'
    assert pair.source_label == NEGATIVE


def test_table_with_wrong_field_count_is_rejected(tmp_path):
    write(tmp_path / "train.tsv", "en_toxic_comment\ten_neutral_comment\nonly\n")
    with pytest.raises(ValueError):
        READERS["paradetox"](tmp_path, {})


def test_cad_pairs_follow_batch_identifiers(tmp_path):
    content = 'Sentiment\tText\tbatch_id\nNegative\tbad\t7\nPositive\t"a ""good"""\t7\n'
    for name in ("train", "dev", "test"):
        write(tmp_path / f"{name}_paired.tsv", content)
    pairs = READERS["imdb_cad"](tmp_path, {})
    assert [pair.split for pair in pairs] == ["train", "validation", "test"]
    assert pairs[0].positive.text == 'a "good"'
    assert pairs[0].source_label == NEGATIVE


def test_contrast_rows_are_aligned_and_must_flip(tmp_path):
    write(tmp_path / "test_original.tsv", "Sentiment\tText\nPositive\tgood\n")
    write(tmp_path / "test_contrast.tsv", "Sentiment\tText\nNegative\tbad\n")
    [pair] = READERS["imdb_contrast"](tmp_path, {})
    assert (pair.positive.text, pair.negative.text, pair.split) == ("good", "bad", "test")
    assert pair.source_label == POSITIVE
    write(tmp_path / "test_contrast.tsv", "Sentiment\tText\nPositive\tbad\n")
    with pytest.raises(ValueError):
        READERS["imdb_contrast"](tmp_path, {})


def multiblimp_row(sentence, wrong, treebank, identifier):
    metadata = str({"sent_id": identifier, "text": sentence, "treebank": f"UD_Portuguese-{treebank}/x.conllu"})
    return f'{sentence}\t{wrong}\t"{metadata}"\n'


def test_multiblimp_uses_the_grammatical_sentence_as_source(tmp_path):
    write(tmp_path / "data.tsv", "sen\twrong_sen\tmetadata\n" + multiblimp_row("Ele canta", "Ele cantam", "GSD", "s1"))
    [pair] = READERS["multiblimp_pt"](tmp_path, {"sentence_gap": 20})
    assert (pair.positive.text, pair.negative.text, pair.split, pair.family) == ("Ele canta", "Ele cantam", None, "")
    assert pair.source_label == POSITIVE


def test_multiblimp_sentences_of_one_document_form_a_family():
    sources = [
        ("UD_Portuguese-Bosque", "CF12-3"),
        ("UD_Portuguese-Bosque", "CF12-10"),
        ("UD_Portuguese-Bosque", "CF1-2"),
        ("UD_Portuguese-PetroGold", "20-20140904-TESEDSC_0-1094"),
        ("UD_Portuguese-PetroGold", "20-20140904-TESEDSC_0-7"),
        ("UD_Portuguese-Porttinari", "FOLHA_DOC002049_SENT020"),
        ("UD_Portuguese-Porttinari", "FOLHA_DOC002049_SENT001"),
        ("UD_Portuguese-PUD", "n01060069"),
        ("UD_Portuguese-PUD", "n01060070"),
        ("UD_Portuguese-GSD", "train-s2226"),
        ("UD_Portuguese-CINTIL", "140"),
        ("UD_Portuguese-CINTIL", "100"),
        ("UD_Portuguese-CINTIL", "120"),
        ("UD_Portuguese-CINTIL", "161"),
    ]
    found = source_documents(sources, 20)
    assert found[0] == found[1] != found[2]
    assert found[3] == found[4] and found[5] == found[6] and found[7] == found[8] and found[9] == ""
    assert found[10] == found[11] == found[12] != found[13]


def test_porsimplessent_keeps_changed_sentences_and_their_production(tmp_path):
    header = "production_id\tlevel\tchanged\tsplit\tsentence_text_from\tsentence_text_to\n"
    rows = '7\tORI->NAT\tN\tN\tigual\tigual\n7\tORI->NAT\tS\tN\t"difícil\tfácil\n'
    write(tmp_path / "pss3_align_no_splits_ori_nat.tsv", header + rows)
    [pair] = READERS["porsimplessent"](tmp_path, {"variety": "pt-BR"})
    assert (pair.key, pair.family) == ("2", "7")
    assert (pair.positive.text, pair.negative.text) == ('"difícil', "fácil")


def test_museum_files_must_be_aligned(tmp_path):
    write(tmp_path / "test.complex", "a\nb\n")
    write(tmp_path / "test.simple", "c\nd\n")
    pairs = READERS["museum_pt"](tmp_path, {})
    assert [(pair.positive.text, pair.negative.text, pair.split) for pair in pairs] == [
        ("a", "c", "test"),
        ("b", "d", "test"),
    ]
    write(tmp_path / "test.simple", "c\n")
    with pytest.raises(ValueError):
        READERS["museum_pt"](tmp_path, {})


def test_pairs_of_one_family_share_a_group():
    pairs = [
        RawPair(str(n), None, Member(f"{n}p", f"{word} um"), Member(f"{n}n", f"{word} dois"), POSITIVE, family)
        for n, (word, family) in enumerate(
            [("casa", "x"), ("livro", "y"), ("navio", "x"), ("pedra", ""), ("vento", "")]
        )
    ]
    digests, splits, _ = assign_groups(pairs)
    assert digests[0] == digests[2] and splits[0] == splits[2]
    assert len(set(digests)) == 4


def test_modified_raw_file_is_rejected(tmp_path):
    write(tmp_path / "raw.txt", "changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ensure_file({"name": "raw.txt", "sha256": "0" * 64}, tmp_path)


def test_archive_extraction_keeps_only_matching_members(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("root/keep/1.txt", "root/../escape.txt", "root/other.py"):
            member = tarfile.TarInfo(name)
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
    extract_members(buffer.getvalue(), r"keep/[0-9]+\.txt", tmp_path / "out")
    files = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()]
    assert files == ["out/keep/1.txt"]
    assert len(tree_sha256(tmp_path / "out")) == 64


def test_configuration_lists_every_reader():
    config = load_config()
    assert selected_corpora(config, "all") == list(config["corpora"])
    assert set(config["corpora"]) == set(READERS)
    with pytest.raises(ValueError):
        selected_corpora(config, "unknown")

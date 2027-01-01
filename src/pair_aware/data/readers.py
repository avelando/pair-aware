import ast
import csv
import json
import re
from collections.abc import Callable
from pathlib import Path

from pair_aware.data.records import Member, RawPair
from pair_aware.schema import NEGATIVE, POSITIVE, SPLITS

csv.field_size_limit(10**8)

SPLIT_FILES = {"train": "train", "validation": "dev", "test": "test"}
SOURCE_DOCUMENTS = {
    "UD_Portuguese-Bosque": r"(.+)-\d+[A-Za-z]?$",
    "UD_Portuguese-PetroGold": r"(\d+)-",
    "UD_Portuguese-Porttinari": r"(.+_DOC\d+)_",
    "UD_Portuguese-PUD": r"([nw]\d{5})",
}
NUMBERED_TREEBANKS = ("UD_Portuguese-CINTIL",)


def read_table(path: Path, delimiter: str, header: list[str], quoted: bool = True) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(
            csv.reader(
                handle, delimiter=delimiter, strict=True, quoting=csv.QUOTE_MINIMAL if quoted else csv.QUOTE_NONE
            )
        )
    if not rows or rows[0] != header:
        raise ValueError(f"Unexpected header in {path}")
    for number, row in enumerate(rows[1:], start=1):
        if len(row) != len(header):
            raise ValueError(f"Row {number} of {path} has {len(row)} fields")
    return [dict(zip(header, row)) for row in rows[1:]]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def puntuguese_variety(identifier: str, specification: dict) -> str:
    source = identifier.split(".")[0]
    return "pt-PT" if source in specification["pt_pt_sources"] else "pt-BR"


def puntuguese_pairs(rows: list[dict], split: str, specification: dict) -> list[RawPair]:
    members: dict[str, dict[int, Member]] = {}
    for row in rows:
        pair_key, suffix = row["id"].rsplit(".", 1)
        label = int(row["label"])
        if {"H": POSITIVE, "N": NEGATIVE}[suffix] != label:
            raise ValueError(f"Suffix and label disagree for {row['id']}")
        sides = members.setdefault(pair_key, {})
        if label in sides:
            raise ValueError(f"Repeated member: {row['id']}")
        variety = puntuguese_variety(row["id"], specification)
        sides[label] = Member(row["id"], row["text"], variety)
    incomplete = [key for key, sides in members.items() if len(sides) != 2]
    if incomplete:
        raise ValueError(f"Incomplete pairs in {split}: {incomplete[:5]}")
    return [RawPair(key, split, sides[POSITIVE], sides[NEGATIVE], POSITIVE) for key, sides in members.items()]


def read_puntuguese(directory: Path, specification: dict) -> list[RawPair]:
    pairs = []
    for split in SPLITS:
        rows = read_jsonl(directory / f"{split}.jsonl")
        pairs += puntuguese_pairs(rows, split, specification)
    return pairs


def read_fakebr(directory: Path, specification: dict) -> list[RawPair]:
    root = directory / "size_normalized_texts"
    numbers = {int(path.stem) for path in (root / "fake").glob("*.txt")}
    if numbers != {int(path.stem) for path in (root / "true").glob("*.txt")}:
        raise ValueError("Fake and true file numbers differ")
    variety = specification["variety"]
    pairs = []
    for number in sorted(numbers):
        fake, true = (
            Member(
                f"{side}/{number}",
                (root / side / f"{number}.txt").read_text(encoding="utf-8-sig"),
                variety,
            )
            for side in ("fake", "true")
        )
        pairs.append(RawPair(str(number), None, fake, true, NEGATIVE))
    return pairs


def read_faketruebr(directory: Path, specification: dict) -> list[RawPair]:
    header = ["title_fake", "fake", "link_f", "true", "link_t"]
    rows = read_table(directory / "FakeTrueBr_corpus.csv", ",", header)
    variety = specification["variety"]
    return [
        RawPair(
            str(number),
            None,
            Member(f"{number}.fake", row["fake"], variety),
            Member(f"{number}.true", row["true"], variety),
            NEGATIVE,
        )
        for number, row in enumerate(rows, start=1)
    ]


def cad_pairs(rows: list[dict], split: str) -> list[RawPair]:
    batches: dict[str, list[dict]] = {}
    for row in rows:
        batches.setdefault(row["batch_id"], []).append(row)
    pairs = []
    for batch, members in batches.items():
        sides = {row["Sentiment"]: row for row in members}
        if len(members) != 2 or set(sides) != {"Positive", "Negative"}:
            raise ValueError(f"Batch {batch} of {split} is not a sentiment pair")
        positive, negative = (
            Member(f"{split}.{batch}.{name}", sides[name]["Text"]) for name in ("Positive", "Negative")
        )
        source = POSITIVE if members[0]["Sentiment"] == "Positive" else NEGATIVE
        pairs.append(RawPair(f"{split}.{batch}", split, positive, negative, source))
    return pairs


def read_imdb_cad(directory: Path, specification: dict) -> list[RawPair]:
    pairs = []
    for split in SPLITS:
        path = directory / f"{SPLIT_FILES[split]}_paired.tsv"
        rows = read_table(path, "\t", ["Sentiment", "Text", "batch_id"])
        pairs += cad_pairs(rows, split)
    return pairs


def contrast_pair(number: int, original: dict, contrast: dict) -> RawPair:
    sides = {
        original["Sentiment"]: Member(f"{number}.original", original["Text"]),
        contrast["Sentiment"]: Member(f"{number}.contrast", contrast["Text"]),
    }
    if set(sides) != {"Positive", "Negative"}:
        raise ValueError(f"Row {number} does not flip the sentiment")
    source = POSITIVE if original["Sentiment"] == "Positive" else NEGATIVE
    return RawPair(str(number), "test", sides["Positive"], sides["Negative"], source)


def read_imdb_contrast(directory: Path, specification: dict) -> list[RawPair]:
    original, contrast = (
        read_table(directory / f"test_{name}.tsv", "\t", ["Sentiment", "Text"]) for name in ("original", "contrast")
    )
    if len(original) != len(contrast):
        raise ValueError("Original and contrast files have different lengths")
    return [contrast_pair(number, left, right) for number, (left, right) in enumerate(zip(original, contrast), start=1)]


def paradetox_pair(number: int, row: dict) -> RawPair:
    toxic = Member(f"{number}.toxic", row["en_toxic_comment"])
    neutral = Member(f"{number}.neutral", row["en_neutral_comment"])
    return RawPair(str(number), None, toxic, neutral, POSITIVE)


def read_paradetox(directory: Path, specification: dict) -> list[RawPair]:
    header = ["en_toxic_comment", "en_neutral_comment"]
    rows = read_table(directory / "train.tsv", "\t", header)
    return [paradetox_pair(number, row) for number, row in enumerate(rows, start=1)]


def source_document(treebank: str, sentence: str) -> str:
    pattern = SOURCE_DOCUMENTS.get(treebank)
    found = re.match(pattern, sentence) if pattern else None
    return f"{treebank}:{found.group(1)}" if found else ""


def neighbouring_sentences(numbers: list[int], gap: int) -> dict[int, int]:
    ordered = sorted(set(numbers))
    first: dict[int, int] = {}
    for previous, number in zip([None, *ordered], ordered):
        first[number] = number if previous is None or number - previous > gap else first[previous]
    return first


def source_documents(sources: list[tuple[str, str]], gap: int) -> list[str]:
    numbered = [int(sentence) for treebank, sentence in sources if treebank in NUMBERED_TREEBANKS]
    first = neighbouring_sentences(numbered, gap)
    return [
        f"{treebank}:{first[int(sentence)]}" if treebank in NUMBERED_TREEBANKS else source_document(treebank, sentence)
        for treebank, sentence in sources
    ]


def read_multiblimp(directory: Path, specification: dict) -> list[RawPair]:
    with (directory / "data.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", strict=True))
    metadata = [ast.literal_eval(row["metadata"]) for row in rows]
    sources = [(item["treebank"].split("/")[0], item["sent_id"]) for item in metadata]
    documents = source_documents(sources, specification["sentence_gap"])
    return [
        RawPair(
            str(number),
            None,
            Member(f"{number}.grammatical", row["sen"]),
            Member(f"{number}.ungrammatical", row["wrong_sen"]),
            POSITIVE,
            document,
        )
        for number, (row, document) in enumerate(zip(rows, documents), start=1)
    ]


def read_porsimplessent(directory: Path, specification: dict) -> list[RawPair]:
    header = ["production_id", "level", "changed", "split", "sentence_text_from", "sentence_text_to"]
    rows = read_table(directory / "pss3_align_no_splits_ori_nat.tsv", "\t", header, quoted=False)
    return [
        RawPair(
            str(number),
            None,
            Member(f"{number}.original", row["sentence_text_from"], specification["variety"]),
            Member(f"{number}.simplified", row["sentence_text_to"], specification["variety"]),
            POSITIVE,
            row["production_id"],
        )
        for number, row in enumerate(rows, start=1)
        if row["changed"] == "S"
    ]


def read_museum(directory: Path, specification: dict) -> list[RawPair]:
    original, simplified = (
        (directory / f"test.{name}").read_text(encoding="utf-8").splitlines() for name in ("complex", "simple")
    )
    if len(original) != len(simplified):
        raise ValueError("Original and simplified files have different lengths")
    return [
        RawPair(
            str(number), "test", Member(f"{number}.original", left), Member(f"{number}.simplified", right), POSITIVE
        )
        for number, (left, right) in enumerate(zip(original, simplified), start=1)
    ]


READERS: dict[str, Callable[[Path, dict], list[RawPair]]] = {
    "puntuguese": read_puntuguese,
    "fakebr": read_fakebr,
    "faketruebr": read_faketruebr,
    "imdb_cad": read_imdb_cad,
    "imdb_contrast": read_imdb_contrast,
    "paradetox": read_paradetox,
    "multiblimp_pt": read_multiblimp,
    "porsimplessent": read_porsimplessent,
    "museum_pt": read_museum,
}

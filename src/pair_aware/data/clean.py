from collections import Counter
from dataclasses import replace

from pair_aware.data.records import Member, RawPair
from pair_aware.data.text import clean_text, text_key
from pair_aware.schema import POSITIVE


def clean_member(member: Member) -> Member:
    return replace(member, text=clean_text(member.text))


def clean_pair(pair: RawPair) -> RawPair:
    return replace(
        pair,
        positive=clean_member(pair.positive),
        negative=clean_member(pair.negative),
    )


def keys(pair: RawPair) -> tuple[str, str]:
    return text_key(pair.positive.text), text_key(pair.negative.text)


def source_first_keys(pair: RawPair) -> tuple[str, str]:
    positive, negative = keys(pair)
    return (positive, negative) if pair.source_label == POSITIVE else (negative, positive)


def drop_invalid(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    kept = []
    for pair in pairs:
        if not pair.positive.text or not pair.negative.text:
            excluded["empty_text"] += 1
        else:
            kept.append(pair)
    return kept


def contradictory_keys(pairs: list[RawPair]) -> set[str]:
    positives = {keys(pair)[0] for pair in pairs}
    negatives = {keys(pair)[1] for pair in pairs}
    return positives & negatives


def drop_contradictions(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    contradictory = contradictory_keys(pairs)
    kept = []
    for pair in pairs:
        positive, negative = keys(pair)
        if positive == negative:
            excluded["identical_members"] += 1
        elif positive in contradictory or negative in contradictory:
            excluded["contradictory_label"] += 1
        else:
            kept.append(pair)
    return kept


def keep_one_to_one(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    used: dict[str | None, set[str]] = {}
    kept = []
    for pair in pairs:
        seen = used.setdefault(pair.split, set())
        source, counterpart = source_first_keys(pair)
        if source in seen:
            excluded["extra_counterpart_of_source"] += 1
        elif counterpart in seen:
            excluded["repeated_counterpart_text"] += 1
        else:
            seen.update((source, counterpart))
            kept.append(pair)
    return kept


def drop_split_overlap(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    held_out: set[str] = set()
    removed: set[int] = set()
    for split, reason in (
        ("test", ""),
        ("validation", "validation_duplicates_test"),
        ("train", "train_duplicates_heldout"),
    ):
        current: set[str] = set()
        for index, pair in enumerate(pairs):
            if pair.split != split:
                continue
            if held_out.intersection(keys(pair)):
                excluded[reason] += 1
                removed.add(index)
            else:
                current.update(keys(pair))
        held_out |= current
    return [pair for index, pair in enumerate(pairs) if index not in removed]


def clean_pairs(pairs: list[RawPair]) -> tuple[list[RawPair], Counter]:
    excluded: Counter = Counter()
    cleaned = [clean_pair(pair) for pair in pairs]
    cleaned = drop_invalid(cleaned, excluded)
    cleaned = drop_contradictions(cleaned, excluded)
    cleaned = keep_one_to_one(cleaned, excluded)
    return drop_split_overlap(cleaned, excluded), excluded

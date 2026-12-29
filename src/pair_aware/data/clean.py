from collections import Counter
from dataclasses import replace

from pair_aware.data.records import Member, RawPair
from pair_aware.data.text import clean_text, loose_key, model_input
from pair_aware.schema import NEGATIVE


def clean_member(member: Member) -> Member:
    return replace(member, text=clean_text(member.text))


def clean_pair(pair: RawPair) -> RawPair:
    return replace(pair, positive=clean_member(pair.positive), negative=clean_member(pair.negative))


def loose_keys(pair: RawPair) -> tuple[str, str]:
    return loose_key(pair.positive.text), loose_key(pair.negative.text)


def model_inputs(pair: RawPair, lowercase: bool) -> tuple[str, str]:
    return model_input(pair.positive.text, lowercase), model_input(pair.negative.text, lowercase)


def drop_invalid(pairs: list[RawPair], excluded: Counter) -> list[RawPair]:
    kept = [pair for pair in pairs if pair.positive.text and pair.negative.text]
    if len(kept) < len(pairs):
        excluded["empty_text"] = len(pairs) - len(kept)
    return kept


def drop_contradictions(pairs: list[RawPair], excluded: Counter, lowercase: bool) -> list[RawPair]:
    inputs = [model_inputs(pair, lowercase) for pair in pairs]
    contradictory = {positive for positive, _ in inputs} & {negative for _, negative in inputs}
    kept = []
    for pair, (positive, negative) in zip(pairs, inputs):
        if positive == negative:
            excluded["identical_members"] += 1
        elif positive in contradictory or negative in contradictory:
            excluded["contradictory_label"] += 1
        else:
            kept.append(pair)
    return kept


def keep_one_to_one(pairs: list[RawPair], excluded: Counter, lowercase: bool) -> list[RawPair]:
    sources: dict[str | None, set[str]] = {}
    inputs: dict[str | None, set[str]] = {}
    kept = []
    for pair in pairs:
        seen_sources = sources.setdefault(pair.split, set())
        seen_inputs = inputs.setdefault(pair.split, set())
        source = loose_keys(pair)[pair.source_label == NEGATIVE]
        members = model_inputs(pair, lowercase)
        if source in seen_sources:
            excluded["extra_counterpart_of_source"] += 1
        elif seen_inputs.intersection(members):
            excluded["repeated_counterpart_text"] += 1
        else:
            seen_sources.add(source)
            seen_inputs.update(members)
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
            if held_out.intersection(loose_keys(pair)):
                excluded[reason] += 1
                removed.add(index)
            else:
                current.update(loose_keys(pair))
        held_out |= current
    return [pair for index, pair in enumerate(pairs) if index not in removed]


def clean_pairs(pairs: list[RawPair], lowercase: bool = False) -> tuple[list[RawPair], Counter]:
    excluded: Counter = Counter()
    cleaned = [clean_pair(pair) for pair in pairs]
    cleaned = drop_invalid(cleaned, excluded)
    cleaned = drop_contradictions(cleaned, excluded, lowercase)
    cleaned = keep_one_to_one(cleaned, excluded, lowercase)
    return drop_split_overlap(cleaned, excluded), excluded

import pandas as pd
import torch

from pair_aware.schema import NEGATIVE, POSITIVE

Encoding = dict[str, list[int]]


def tokenize(tokenizer, texts: list[str], max_length: int) -> list[Encoding]:
    encoded = tokenizer(texts, truncation=True, max_length=max_length)
    keys = list(encoded.keys())
    return [{key: encoded[key][index] for key in keys} for index in range(len(texts))]


def collate(
    encodings: list[Encoding], pad_token_id: int, device: torch.device
) -> dict[str, torch.Tensor]:
    width = max(len(encoding["input_ids"]) for encoding in encodings)
    return {
        key: torch.tensor(
            [
                _pad(encoding[key], width, pad_token_id if key == "input_ids" else 0)
                for encoding in encodings
            ],
            dtype=torch.long,
            device=device,
        )
        for key in encodings[0]
    }


def _pad(values: list[int], width: int, filler: int) -> list[int]:
    return list(values) + [filler] * (width - len(values))


def pair_positions(train: pd.DataFrame, pairs: pd.DataFrame) -> list[tuple[int, int]]:
    index = pd.Index(train["example_id"])
    positives = index.get_indexer(pairs["positive_id"])
    negatives = index.get_indexer(pairs["negative_id"])
    _validate_coverage(train, positives, negatives)
    ordered = pairs.assign(first=positives, second=negatives).sort_values("positive_id")
    return list(zip(ordered["first"].tolist(), ordered["second"].tolist()))


def _validate_coverage(train: pd.DataFrame, positives, negatives) -> None:
    used = [*positives.tolist(), *negatives.tolist()]
    if min(used, default=-1) < 0 or sorted(used) != list(range(len(train))):
        raise ValueError("Pairs must use every training text exactly once")
    labels = train["label"].to_numpy()
    if not ((labels[positives] == POSITIVE).all() and (labels[negatives] == NEGATIVE).all()):
        raise ValueError("Pair columns do not match the labels")


def epoch_batches(
    size: int,
    pairs: list[tuple[int, int]] | None,
    texts_per_batch: int,
    generator: torch.Generator,
) -> list[list[int]]:
    if pairs is None:
        order = torch.randperm(size, generator=generator).tolist()
        return chunk(order, texts_per_batch)
    order = torch.randperm(len(pairs), generator=generator).tolist()
    return [
        [pairs[i][0] for i in selected] + [pairs[i][1] for i in selected]
        for selected in chunk(order, texts_per_batch // 2)
    ]


def chunk(items: list, size: int) -> list[list]:
    return [items[start : start + size] for start in range(0, len(items), size)]

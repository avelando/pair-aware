import hashlib

SPLIT_SEED = 42
VALIDATION_SHARE = 0.1
TEST_SHARE = 0.2


def rank(digest: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{digest}".encode("utf-8")).hexdigest()


def split_groups(digests: list[str], seed: int = SPLIT_SEED) -> dict[str, str]:
    ordered = sorted(set(digests), key=lambda digest: rank(digest, seed))
    test = round(len(ordered) * TEST_SHARE)
    validation = round(len(ordered) * VALIDATION_SHARE)
    train = len(ordered) - validation - test
    names = ["train"] * train + ["validation"] * validation + ["test"] * test
    return dict(zip(ordered, names))

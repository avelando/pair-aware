from dataclasses import dataclass


@dataclass(frozen=True)
class Member:
    key: str
    text: str
    variety: str = ""


@dataclass(frozen=True)
class RawPair:
    key: str
    split: str | None
    positive: Member
    negative: Member
    source_label: int
    family: str = ""

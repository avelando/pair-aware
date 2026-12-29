import re
import unicodedata

LINE_BREAK_TAG = re.compile(r"<\s*/?\s*br\s*/?\s*>", re.IGNORECASE)
WORD = re.compile(r"\w+")
NORMALIZATION = "Unicode NFC, HTML line-break tags to spaces, whitespace collapsed"


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = LINE_BREAK_TAG.sub(" ", text)
    return " ".join(text.split())


def loose_key(text: str) -> str:
    folded = clean_text(text).casefold()
    return " ".join(WORD.findall(folded)) or folded


def model_input(text: str, lowercase: bool) -> str:
    cleaned = clean_text(text)
    return cleaned.lower() if lowercase else cleaned

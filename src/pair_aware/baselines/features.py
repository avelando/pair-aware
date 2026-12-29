import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

LANGUAGES = {"pt": "portuguese", "en": "english", "es": "spanish", "fr": "french", "de": "german", "it": "italian"}


def corpus_language(train: pd.DataFrame) -> str:
    if "language" not in train.columns or train["language"].nunique() != 1:
        raise ValueError("Corpus stopwords need a training frame with a single language")
    return str(train["language"].iloc[0])


def stopword_list(choice: str | None, train: pd.DataFrame) -> list[str] | None:
    if choice is None or choice == "none":
        return None
    language = corpus_language(train) if choice == "corpus" else choice
    code = language.lower().replace("_", "-").split("-")[0]
    return stopwords.words(LANGUAGES.get(code, code))


def build_vectorizer(train: pd.DataFrame, params: dict) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        ngram_range=params["ngram_range"],
        stop_words=stopword_list(params["stop_words"], train),
        min_df=params["min_df"],
        sublinear_tf=params["sublinear_tf"],
    )
    return vectorizer.fit(train["text"])

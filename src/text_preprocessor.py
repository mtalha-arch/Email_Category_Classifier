
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import TreebankWordTokenizer


# Required NLTK resources
def download_nltk_resources():
    resources = ["stopwords", "wordnet", "omw-1.4"]

    for resource in resources:
        nltk.download(resource, quiet=True)


download_nltk_resources()


# Initialize NLP tools
tokenizer = TreebankWordTokenizer()
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def clean_text(text):
    """Remove unnecessary characters and convert text to lowercase."""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_text(text):
    """Clean, tokenize, remove stopwords, and lemmatize email text."""

    cleaned_text = clean_text(text)
    tokens = tokenizer.tokenize(cleaned_text)

    filtered_tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in filtered_tokens
    ]

    return " ".join(lemmatized_tokens)


def stem_text(text):
    """Apply stemming to demonstrate word-root reduction."""

    cleaned_text = clean_text(text)
    tokens = tokenizer.tokenize(cleaned_text)

    return " ".join(stemmer.stem(word) for word in tokens)

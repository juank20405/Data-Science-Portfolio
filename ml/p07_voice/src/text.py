"""Getting customer text ready: repairs, masking, normalisation, and the three ways of cutting a sentence into units.

Everything here is a plain function of the text. Nothing is fitted, so nothing can leak from the exam period.
"""

from __future__ import annotations

import html
import re
import unicodedata

import numpy as np
import pandas as pd
import simplemma
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"<\w+>|[a-záéíóúñü]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*", re.I)
TOKEN = re.compile(r"<\w+>|[a-záéíóúñü]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*|[^\w\s]", re.I)
PHONE, EMAIL = re.compile(r"\b555-01\d{2}\b"), re.compile(r"\b[\w.]+@[\w.-]+\.\w+\b")
ORDER = re.compile(r"#?\bKB[- ]?\d{5,7}\b|#\d{5,7}\b", re.I)
LINK = re.compile(r"\b(?:www\.)?[\w-]+\.example(?:\.com)?(?:/\S*)?", re.I)
SHORTHAND = [(r"\bcust svc\b", "customer service"), (r"\bw/", "with "), (r"\bbc\b", "because"), (r"&", " and "), (r"\bthru\b", "through"), (r"\bu\b", "you"), (r"\bppl\b", "people")]
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "nowhere", "cannot", "without", "couldnt", "wouldnt", "didnt", "doesnt", "wasnt", "isnt", "wont", "cant", "dont"}
STOP_ALL = frozenset(ENGLISH_STOP_WORDS)
STOP = frozenset(w for w in ENGLISH_STOP_WORDS if w not in NEGATIONS)  # the usual list minus the words that turn a sentence around
_STEM = PorterStemmer()


def repair(text: str) -> str:
    """Undo what the systems did to the text: markup, character entities, odd unicode, runs of spaces."""
    text = html.unescape(str(text)).replace("<br>", " ")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def mask(text: str) -> str:
    """Replace what identifies a person or an order by a placeholder. Done before any text leaves for a model."""
    return ORDER.sub("<order>", EMAIL.sub("<email>", PHONE.sub("<phone>", text)))


def normalise(text: str) -> str:
    """One spelling for the same thing: repaired, masked, lower case, 'soooo' cut to 'soo', shorthand written out."""
    text = mask(repair(text)).lower()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    for pattern, full in SHORTHAND:
        text = re.sub(pattern, full, text)
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    """Word tokens of a normalised text: letters (with an apostrophe inside), numbers, and placeholders."""
    return WORD.findall(text)


def pieces(text: str) -> list[str]:
    """Like `words`, but punctuation and emoji are kept as tokens of their own."""
    return TOKEN.findall(text)


def stems(tokens: list[str]) -> list[str]:
    """Porter stemming: chop the ending off by rule. Fast, and not always a word ('deliveries' becomes 'deliveri')."""
    return [_STEM.stem(t) for t in tokens]


def lemmas(tokens: list[str], lang: str = "en") -> list[str]:
    """Lemmatisation: look the word up and return its dictionary form ('was' becomes 'be')."""
    return [simplemma.lemmatize(t, lang=lang) for t in tokens]


def language(text: str) -> str:
    """'es' when the words look Spanish, otherwise 'en'. Very short texts are left as English."""
    scores = dict(simplemma.langdetect(text, lang=("en", "es")))
    return "es" if scores.get("es", 0) > max(0.5, scores.get("en", 0)) else "en"


def looks_like_spam(text: str) -> bool:
    return bool(LINK.search(text) or re.search(r"working from home|@\w+\d{3}\b|use code \w+", text, flags=re.I))


def prepare(frame: pd.DataFrame, when: str, who: str = "customer_id") -> tuple[pd.DataFrame, dict[str, int]]:
    """Repair a table of texts and mark what a model should not learn from. Returns the table and what was found."""
    out = frame.copy()
    raw = out["text"].fillna("").astype(str)
    out["text"] = raw.map(repair)
    out["blank"] = out["text"].str.len() == 0
    day = pd.to_datetime(out[when]).dt.normalize()
    out["repeat"] = out.assign(day=day).duplicated([who, "day", "text"], keep="first") & ~out["blank"]
    out["spam"] = out["text"].map(looks_like_spam)
    out["lang"] = np.where(out["blank"], "en", out["text"].map(language))
    out["has_contact"] = raw.str.contains(PHONE) | raw.str.contains(EMAIL)
    out["clean"] = out["text"].map(normalise)
    found = {"texts with markup or character entities": int((raw.str.contains("<br>|&#39;|&amp;")).sum()), "texts with no words": int(out["blank"].sum()), "the same text posted twice by one customer on one day": int(out["repeat"].sum()),
             "texts that look like advertising": int(out["spam"].sum()), "texts in Spanish": int((out["lang"] == "es").sum()), "texts with a phone number or an email address": int(out["has_contact"].sum())}  # fmt: skip
    return out, found

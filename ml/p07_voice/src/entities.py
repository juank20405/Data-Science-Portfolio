"""Finding the things a text names: products, people, places, dates, amounts and order numbers.

Two readers with the same interface (a text in, a set of (start, end, type) character spans out):

* a rule-based one: patterns for what has a format, lists for what has a known inventory;
* a conditional random field (CRF): a model that tags every token as beginning, inside or outside an entity, looking
  at the token, its shape, its neighbours and the tag before it.
"""

from __future__ import annotations

import re

import sklearn_crfsuite

from mlkit import nlp

KINDS = ["PRODUCT", "PERSON", "LOCATION", "DATE", "MONEY", "ORDER"]
PIECE = re.compile(r"\$?\d+(?:[.,/]\d+)*(?:st|nd|rd|th)?|#|[^\W\d_]+(?:'[^\W\d_]+)?|[^\w\s]", re.I)
MONTHS = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
MESES = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre"
DAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
PATTERNS = [
    ("ORDER", re.compile(r"#?\bKB[- ]?\d{6}\b|#\d{6}\b", re.I)),
    ("MONEY", re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*(?:\.\d{2})?\s?(?:dollars|bucks|usd|d[oó]lares)\b", re.I)),
    ("DATE", re.compile(rf"\b(?:{MONTHS})\.? \d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}} de (?:{MESES})\b|\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b|\bthe \d{{1,2}}(?:st|nd|rd|th)\b|\b(?:last )?(?:{DAYS})\b", re.I)),
]


def pieces(text: str) -> list[tuple[str, int, int]]:
    """Tokens with the characters they cover, so that a tag can be turned back into an exact stretch of the text."""
    return [(m.group(), m.start(), m.end()) for m in PIECE.finditer(text)]


class Rules:
    """Patterns for formats, lists for inventories. The lists come from the company's own catalogue and from names seen in the labelled texts."""

    def __init__(self, brands: list[str], cities: list[str], names: list[str], prefixes: list[str]):
        brand = "|".join(sorted(map(re.escape, brands), key=len, reverse=True))
        code = rf"(?:{'|'.join(sorted(map(re.escape, prefixes)))})[- ]?\d{{4}}"
        self.product = re.compile(rf"\b(?:(?:{brand}) )?{code}\b|\b(?:{brand})\b", re.I)
        self.city = re.compile(rf"\b(?:{'|'.join(map(re.escape, cities))})\b", re.I)
        self.name = re.compile(rf"\b(?:{'|'.join(map(re.escape, names))})\b")  # case kept on purpose: 'sam', 'dan', 'grace' and 'may' are also words

    def spans(self, text: str) -> set[tuple[int, int, str]]:
        found: list[tuple[int, int, str]] = []
        for kind, pattern in PATTERNS + [("PRODUCT", self.product), ("LOCATION", self.city), ("PERSON", self.name)]:
            for m in pattern.finditer(text):
                if not any(m.start() < e and s < m.end() for s, e, _ in found):  # first pattern wins where two overlap
                    found.append((m.start(), m.end(), kind))
        return set(found)


def shape(token: str) -> str:
    """'RF' -> 'AA', 'Tom' -> 'Aa', '8920' -> '9999', '$399' -> '$999': what a token looks like, without what it says."""
    out = re.sub(r"[A-ZÁÉÍÓÚÑ]", "A", token)
    out = re.sub(r"[a-záéíóúñ]", "a", out)
    out = re.sub(r"\d", "9", out)
    return re.sub(r"(.)\1{3,}", r"\1\1\1\1", out)


def features(tokens: list[str], i: int) -> dict:
    """What the CRF sees of token i: itself, its looks, its ends, and the two tokens on each side."""
    t = tokens[i]
    low = t.lower()
    out = {"bias": 1.0, "low": low, "shape": shape(t), "pre2": low[:2], "pre3": low[:3], "suf2": low[-2:], "suf3": low[-3:], "digit": t.isdigit(), "title": t.istitle(), "upper": t.isupper(), "len": min(len(t), 10), "first": i == 0}
    for d in (-2, -1, 1, 2):
        if 0 <= i + d < len(tokens):
            n = tokens[i + d]
            out[f"{d}:low"] = n.lower()
            out[f"{d}:shape"] = shape(n)
        else:
            out[f"{d}:edge"] = True
    return out


class Tagger:
    """A linear-chain conditional random field over BIO tags."""

    def __init__(self, c1: float = 0.05, c2: float = 0.05, max_iterations: int = 80):
        self.model = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations, all_possible_transitions=True)

    @staticmethod
    def _sequence(text: str) -> tuple[list[dict], list[tuple[int, int]]]:
        cut = pieces(text)
        tokens = [t for t, _, _ in cut]
        return [features(tokens, i) for i in range(len(tokens))], [(s, e) for _, s, e in cut]

    def fit(self, texts: list[str], gold: list[set]) -> "Tagger":
        rows, tags = [], []
        for text, spans in zip(texts, gold):
            feats, offsets = self._sequence(text)
            rows.append(feats)
            tags.append(nlp.tags_from_spans(spans, offsets))
        self.model.fit(rows, tags)
        return self

    def spans(self, text: str) -> set[tuple[int, int, str]]:
        feats, offsets = self._sequence(text)
        return nlp.spans_from_tags(self.model.predict_single(feats), offsets) if feats else set()

    def weights(self, top: int = 12) -> list[tuple[str, str, float]]:
        """The features the model leans on most, with the tag each one argues for."""
        ranked = sorted(self.model.state_features_.items(), key=lambda kv: -kv[1])
        return [(feature, tag, float(w)) for (feature, tag), w in ranked[:top]]

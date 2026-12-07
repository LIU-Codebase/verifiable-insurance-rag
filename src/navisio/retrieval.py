"""In-memory BM25 with heading weighting, one independent ranking per document."""

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from importlib.resources import files
from typing import Protocol

from .models import Document, Hit, Query

STOP = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "does",
    "do",
    "every",
    "mean",
    "in",
    "and",
    "or",
    "of",
    "by",
    "as",
    "to",
    "from",
    "under",
    "for",
    "it",
    "its",
    "with",
    "what",
    "which",
    "when",
    "how",
    "can",
    "be",
    "compare",
    "between",
    "that",
    "this",
    "has",
    "have",
    "their",
    "they",
    "than",
    "into",
    "on",
    "at",
    "vs",
    "versus",
    "confronta",
    "confronto",
    "che",
    "di",
    "il",
    "la",
    "i",
    "le",
    "lo",
    "gli",
    "un",
    "una",
    "e",
    "o",
    "da",
    "per",
    "del",
    "dei",
    "delle",
    "della",
    "al",
    "nel",
    "alla",
    "come",
    "quale",
    "quali",
    "cosa",
    "si",
    "con",
    "tra",
    "ai",
    "all",
}


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in normalized if not unicodedata.combining(c))
    plain = re.sub(r"\br\.c\.([tp])\.?", r"rc\1", plain)
    return re.findall(r"[^\W_]+", plain)


@cache
def terminology():
    return json.loads(
        files("navisio").joinpath("terms.json").read_text(encoding="utf8")
    )


@cache
def phrases():
    return {
        tuple(words(alias))
        for group in terminology().values()
        for aliases in group.values()
        for alias in aliases
        if len(words(alias)) > 1
    }


def features(text: str) -> Counter:
    tokens = words(text)
    counts = Counter(tokens)
    for size in sorted({len(p) for p in phrases()}):
        for group in zip(*(tokens[offset:] for offset in range(size))):
            if group in phrases():
                counts[" ".join(group)] += 1
    return counts


def understand(question: str, documents: list[Document]) -> Query:
    if not question.strip():
        raise ValueError("Enter a non-empty question")
    config = terminology()
    normalized = " " + " ".join(words(question)) + " "
    for doc in documents:
        for name in (doc.product, doc.insurer, doc.doc_id):
            normalized = normalized.replace(" " + " ".join(words(name)) + " ", " ")
    tokens = set(normalized.split()) - {
        w for doc in documents for w in words(doc.insurer)
    }
    matches = {"sections": [], "concepts": []}
    for group, concepts in config.items():
        for concept, aliases in concepts.items():
            if any(" " + " ".join(words(a)) + " " in normalized for a in aliases):
                matches[group].append(concept)
                for alias in aliases:
                    tokens.add(" ".join(words(alias)))
    numeric = tuple(re.findall(r"\d+(?:[.,]\d+)*\s*%?", question))
    intent = (
        "comparison" if {"compare", "confronta", "confronto"} & tokens else "lookup"
    )
    return Query(
        question,
        tuple(matches["sections"]),
        tuple(matches["concepts"]),
        intent,
        tuple(n.strip() for n in numeric),
        tuple(sorted(tokens - STOP)),
    )


@cache
def section_scopes(heading: str) -> frozenset[str]:
    phrase = " " + " ".join(words(heading)) + " "
    return frozenset(
        name
        for name, aliases in terminology()["sections"].items()
        if any(" " + " ".join(words(alias)) + " " in phrase for alias in aliases)
    )


class Retriever(Protocol):
    def search(self, doc: Document, query: Query, k: int) -> list[Hit]: ...


class LexicalRetriever:
    def __init__(self):
        self._indices = {}

    def search(self, doc: Document, query: Query, k: int) -> list[Hit]:
        if k < 1:
            raise ValueError("top-k must be positive")
        if doc not in self._indices:
            postings = defaultdict(list)
            lengths = {}
            sections = {}
            for cid, chunk in doc.chunks.items():
                body = features(chunk.text)
                lengths[cid] = max(1, sum(body.values()))
                heading = set(features(chunk.heading_path))
                sections[cid] = section_scopes(chunk.heading_path.partition(">")[0])
                for term in body.keys() | heading:
                    postings[term].append((cid, body[term], term in heading))
            self._indices[doc] = (
                postings,
                lengths,
                sections,
                sum(lengths.values()) / len(lengths),
            )
        postings, lengths, sections, avg_len = self._indices[doc]
        scores = Counter()
        for term in query.terms:
            entries = postings.get(term, ())
            idf = math.log1p((len(lengths) - len(entries) + 0.5) / (len(entries) + 0.5))
            for cid, tf, heading_match in entries:
                norm = 1.2 * (0.25 + 0.75 * lengths[cid] / avg_len)
                scores[cid] += idf * (2.2 * tf / (tf + norm) + 2 * heading_match)
        # A contractual section heading is stronger scope evidence than a body mention.
        requested = set(query.sections)
        for cid in list(scores):
            if requested & sections[cid]:
                scores[cid] *= 2
            elif requested & {"RCT", "RCP"} and sections[cid] & {"RCT", "RCP"}:
                del scores[cid]
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))
        return [Hit(doc.chunks[cid], scores[cid]) for cid in ranked[:k]]

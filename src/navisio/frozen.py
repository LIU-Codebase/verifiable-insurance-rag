"""Versioned, ordered evidence input shared by all extraction modes."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .adapter import Corpus, DataError
from .contract import Structure, root
from .engine import verify
from .models import Evidence, EvidenceLink, Qualification


def digest(value) -> str:
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(data.encode()).hexdigest()


def save_new(path: Path, data) -> None:
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as stream:
        stream.write(content)


@dataclass(frozen=True)
class FrozenInput:
    input_hash: str
    revision: str
    question: str
    documents: tuple[str, ...]
    retrieval: dict
    evidence: tuple[Evidence, ...]


def freeze(result: dict, retrieval: dict) -> dict:
    sides = result["side_by_side"]
    payload = {
        "version": 1,
        "revision": result["revision"],
        "question": result["query"]["question"],
        "documents": [{"doc_id": s["doc_id"], "edition": s["edition"]} for s in sides],
        "retrieval": retrieval,
        "evidence": result["evidence"],
    }
    return {"input_hash": digest(payload), "input": payload}


def unpack(bundle: dict, corpus: Corpus) -> FrozenInput:
    data = bundle["input"]
    if (
        data["version"] != 1
        or digest(data) != bundle["input_hash"]
        or data["revision"] != corpus.revision
    ):
        raise DataError("Evidence digest, registry revision or format mismatch")
    if (
        not isinstance(data["retrieval"], dict)
        or not data["retrieval"]
        or not isinstance(data["question"], str)
    ):
        raise DataError("Missing retrieval configuration or question")
    docs = {}
    for side in data["documents"]:
        did = side["doc_id"]
        if (
            did in docs
            or did not in corpus.documents
            or side["edition"] != corpus.documents[did].edition
        ):
            raise DataError("Invalid document or edition in frozen input")
        docs[did] = corpus.documents[did]
    if not docs:
        raise DataError("Frozen input has no selected documents")
    ledger = {}
    structures = {}
    for raw in data["evidence"]:
        row = raw.copy()
        for name in ("pages", "source_block_ids", "classifications", "reference_notes"):
            row[name] = tuple(row[name])
        row["qualifications"] = tuple(Qualification(**q) for q in row["qualifications"])
        row["related_evidence"] = tuple(
            EvidenceLink(**q) for q in row["related_evidence"]
        )
        ev = Evidence(**row)
        verify(corpus, ev)
        doc = docs.get(ev.doc_id)
        if doc is None or ev.edition != doc.edition or ev.evidence_id in ledger:
            raise DataError("Unexpected document, edition or duplicate evidence")
        if doc not in structures:
            structures[doc] = Structure(doc)
        if (
            ev.article != structures[doc].article[ev.chunk_id]
            or ev.section_heading != root(doc.chunks[ev.chunk_id])
            or ev.provenance != "provenance_verified"
            or ev.semantic_support != "not_checked"
        ):
            raise DataError("Invalid frozen provenance metadata")
        ledger[ev.evidence_id] = ev
    for ev in ledger.values():
        for link in ev.related_evidence:
            other = ledger.get(link.evidence_id)
            if other is None or other.doc_id != ev.doc_id:
                raise DataError("Frozen evidence link outside product")
    return FrozenInput(
        bundle["input_hash"],
        corpus.revision,
        data["question"],
        tuple(docs),
        data["retrieval"],
        tuple(ledger.values()),
    )

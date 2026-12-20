"""One reusable entry point for programs and the HTTP API.

``Service.analyze`` runs the frozen deterministic workflow exactly as the CLI
does (``workflow.analyze``), then optionally appends the review-only
supplements.  It returns one JSON-serialisable dictionary that separates:

* ``comparisons`` / ``facts``: the established deterministic output;
* ``supplement``: review-only material (calculations, territorial candidates,
  continuation passages) that is never merged into the facts;
* ``evidence``: the source ledger every identifier above refers to.
"""

import json
import tempfile
import threading
from pathlib import Path
from time import perf_counter

from .adapter import Corpus, load_registry
from .supplement import augment, provisions, supplement
from .workflow import analyze

API_VERSION = "1.0"
REVIEW_NOTICE = (
    "Review-only supplement: candidate wording and conditional calculations for a"
    " reviewer. Customer activation is unknown and nothing here is an established fact."
)


MODES = ("fast", "hybrid", "max")


def _fact_lines(deterministic: list, extra: dict | None, per_doc: int = 12) -> dict:
    """Rule-extracted facts per document, shown to the model so it does not contradict them."""
    out: dict[str, list[str]] = {}
    for f in deterministic:
        if f.get("normalized_value") in (None, "", [], {}):
            continue
        wording = " ".join((f.get("wording") or "").split())[:160]
        line = f'- {f["concept"]} = {f["normalized_value"]} (art. {f.get("article")}): "{wording}"'
        rows = out.setdefault(f["doc_id"], [])
        if len(rows) < per_doc and line not in rows:
            rows.append(line)
    for c in (extra or {}).get("facts", []):
        wording = " ".join((c.get("wording") or "").split())[:160]
        rows = out.setdefault(c["doc_id"], [])
        if len(rows) < per_doc + 4:
            rows.append(f'- {c["concept"]}: "{wording}"')
    return out


class ServiceError(ValueError):
    pass


def _evidence_view(e: dict) -> dict:
    return {
        "evidence_id": e["evidence_id"],
        "doc_id": e["doc_id"],
        "chunk_id": e["chunk_id"],
        "heading_path": e["heading_path"],
        "section": e.get("section_heading"),
        "article": e.get("article"),
        "pages": list(e["pages"]),
        "quote": e["quote"],
        "start": e["start"],
        "end": e["end"],
        "roles": list(e.get("roles") or []),
        "retrieval_reason": e.get("retrieval_reason"),
        "provenance": e.get("provenance"),
    }


class Service:
    def __init__(self, registry: Path | str = "data/document_registry.json"):
        self.registry = Path(registry)
        self._lock = threading.Lock()
        self.reload()

    def enable_max(self, ranker, writer=None) -> None:
        """Turn on the max-performance mode (neural ranking; model answers if ``writer`` is given)."""
        self.ranker, self.writer = ranker, writer

    def reload(self) -> None:
        """Re-read the registry (after a document was added)."""
        self.corpus: Corpus = load_registry(self.registry)
        entries = json.loads(self.registry.read_text(encoding="utf-8"))["documents"]
        base = self.registry.resolve().parent.parent
        self.pdfs = {e["doc_id"]: (base / e["pdf"]) for e in entries if e.get("pdf")}

    def documents(self) -> list[dict]:
        out = []
        aliases: dict[str, list[str]] = {}
        for name, doc_id in self.corpus.aliases.items():
            if name != doc_id:
                aliases.setdefault(doc_id, []).append(name)
        for doc in self.corpus.documents.values():
            out.append(
                {
                    "doc_id": doc.doc_id,
                    "aliases": aliases.get(doc.doc_id, []),
                    "insurer": doc.insurer,
                    "product": doc.product,
                    "edition": doc.edition,
                    "segments": len(doc.segments),
                    "chunks": len(doc.chunks),
                    "has_pdf": doc.doc_id in self.pdfs
                    and self.pdfs[doc.doc_id].exists(),
                }
            )
        return out

    def resolve(self, names: list[str]) -> list[str]:
        if len(names) < 1:
            raise ServiceError("Select at least one document")
        resolved = []
        for name in names:
            if name not in self.corpus.aliases:
                raise ServiceError(f"Unknown document {name!r}")
            doc_id = self.corpus.aliases[name]
            if doc_id in resolved:
                raise ServiceError(f"Document {name!r} selected twice")
            resolved.append(doc_id)
        return resolved

    def chunk(self, doc_id: str, chunk_id: str) -> dict:
        doc_id = self.resolve([doc_id])[0]
        chunk = self.corpus.documents[doc_id].chunks.get(chunk_id)
        if chunk is None:
            raise ServiceError(f"Unknown chunk {chunk_id!r} in {doc_id}")
        return {
            "doc_id": doc_id,
            "chunk_id": chunk.chunk_id,
            "logical_segment_id": chunk.logical_segment_id,
            "heading_path": chunk.heading_path,
            "text": chunk.text,
            "pages": list(chunk.pages),
        }

    def analyze(
        self,
        question: str,
        documents: list[str],
        *,
        top_k: int = 14,
        expansion_depth: int = 2,
        include_supplement: bool = True,
        mode: str = "fast",
    ) -> dict:
        question = (question or "").strip()
        if not question:
            raise ServiceError("Empty question")
        if len(question) > 2000:
            raise ServiceError("Question longer than 2000 characters")
        if not 1 <= top_k <= 50:
            raise ServiceError("top_k must be between 1 and 50")
        if not 0 <= expansion_depth <= 8:
            raise ServiceError("expansion_depth must be between 0 and 8")
        if mode not in MODES:
            raise ServiceError("mode must be 'fast', 'hybrid' or 'max'")
        if mode != "fast" and getattr(self, "ranker", None) is None:
            raise ServiceError(f"{mode} mode is not enabled on this server")
        doc_ids = self.resolve(documents)
        if len(doc_ids) < 2:
            raise ServiceError("Select at least two distinct documents to compare")
        start = perf_counter()
        with self._lock, tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            result, data = analyze(
                self.corpus, question, doc_ids, top_k, expansion_depth, folder
            )
            report = (folder / "report.md").read_text(encoding="utf-8")
            files = {
                name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                for name in ("facts", "comparisons", "verification", "evidence")
            }
            extra = None
            calculations = ""
            governing = None
            if include_supplement:
                calculations = augment(question, data["contract_facts"])
                extra = supplement(self.corpus, result)
                timing = {}
                model_answer = ranker_debug = None
                if mode in ("max", "hybrid"):
                    # hybrid: rule-chosen articles where the rules recognise the topic, neural elsewhere
                    need = (
                        doc_ids
                        if mode == "max"
                        else [
                            d
                            for d in doc_ids
                            if not provisions.rules_confident(self.corpus, d, question)
                        ]
                    )
                    candidates = None
                    if need:
                        t0 = perf_counter()
                        candidates, ranker_debug = self.ranker.candidates(
                            self.corpus, need, question
                        )
                        timing["ranking_seconds"] = round(perf_counter() - t0, 3)
                    governing = provisions.find(
                        self.corpus, doc_ids, question, candidates=candidates
                    )
                    if governing and self.writer is not None:
                        t0 = perf_counter()
                        model_answer = self.writer.answer(
                            self.corpus,
                            governing,
                            question,
                            facts=_fact_lines(files["facts"]["deterministic"], extra)
                            if mode == "hybrid"
                            else None,
                            calculations=calculations if mode == "hybrid" else "",
                        )
                        timing["answer_seconds"] = round(perf_counter() - t0, 3)
                else:
                    governing = provisions.find(self.corpus, doc_ids, question)
        claims = {c["fact_id"]: c for c in files["verification"]["claims"]}
        facts = []
        for f in files["facts"]["deterministic"]:
            check = claims.get(f["fact_id"], {})
            facts.append({**f, "assessment": check.get("status")})
        evidence = [_evidence_view(e) for e in files["evidence"]["evidence"]]
        review = None
        if not include_supplement:
            timing, model_answer, ranker_debug = {}, None, None
        if include_supplement and (calculations or extra or governing or model_answer):
            review = {
                "notice": REVIEW_NOTICE,
                "calculations_markdown": calculations or None,
                "candidate_facts": (extra or {}).get("facts", []),
                "continuations": [
                    _evidence_view(e) for e in (extra or {}).get("continuations", [])
                ],
                "markdown": (extra or {}).get("markdown"),
                "governing_provisions": governing,
                "model_answer": model_answer,
                "ranker_debug": ranker_debug,
            }
            report += calculations + ("\n" + extra["markdown"] if extra else "")
            if model_answer:
                from .neural.answer import markdown as answer_markdown

                products = {
                    d.doc_id: f"{d.insurer} · {d.product}"
                    for d in self.corpus.documents.values()
                }
                report += "\n" + answer_markdown(model_answer, products)
            if governing:
                report += "\n" + provisions.markdown(governing)
        out = {
            "api_version": API_VERSION,
            "question": question,
            "documents": [d for d in self.documents() if d["doc_id"] in doc_ids],
            "query": data["query"],
            "comparisons": files["comparisons"]["comparisons"],
            "relationships": files["comparisons"]["relationships"],
            "facts": facts,
            "evidence": evidence,
            "review_supplement": review,
            "report_markdown": report,
            "limitations": data["limitations"],
            "human_reviewed": False,
            "corpus_revision": self.corpus.revision,
            "settings": {
                "top_k": top_k,
                "expansion_depth": expansion_depth,
                "include_supplement": include_supplement,
                "mode": mode,
            },
            "timing": timing,
            "seconds": round(perf_counter() - start, 4),
        }
        from .report import build

        out["report"] = build(out)
        return out

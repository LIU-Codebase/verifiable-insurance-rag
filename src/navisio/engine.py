from dataclasses import replace
from time import perf_counter
from urllib.parse import quote

from .adapter import Corpus, DataError
from .comparison import compare_products
from .contract import HEADING_NUMBER, ContractRetriever, root
from .facts import detect_conflicts, extract_facts
from .models import (
    AuditFinding,
    Candidate,
    Chunk,
    ComparisonItem,
    ComparisonResult,
    Evidence,
    EvidenceLink,
    Query,
)
from .planning import DeterministicPlanner, QueryPlanner
from .qualification import qualify
from .retrieval import Retriever, features


def evidence_key(doc_id: str, chunk_id: str, start: int, end: int) -> str:
    return f"{quote(doc_id, safe='')}/{quote(chunk_id, safe=':')}@{start}-{end}"


def evidence_for(chunk: Chunk, query: Query, *, full_chunk: bool = False) -> Evidence:
    # Prefer a contiguous window rich in query terms. Preserve whitespace and offsets.
    if full_chunk:
        return Evidence(
            evidence_key(chunk.doc_id, chunk.chunk_id, 0, len(chunk.text)),
            chunk.doc_id,
            chunk.chunk_id,
            chunk.logical_segment_id,
            chunk.heading_path,
            chunk.pages,
            chunk.source_block_ids,
            chunk.text,
            0,
            len(chunk.text),
        )
    size = 500
    terms = set(query.terms)
    last = max(0, len(chunk.text) - size)
    starts = [*range(0, last, max(1, size // 2)), last]
    start = max(
        starts,
        key=lambda i: len(terms.intersection(features(chunk.text[i : i + size]))),
    )
    end = min(start + size, len(chunk.text))
    while (
        start > 0
        and start < end - 1
        and chunk.text[start - 1].isalnum()
        and chunk.text[start].isalnum()
    ):
        start += 1
    while (
        end < len(chunk.text)
        and end > start + 1
        and chunk.text[end - 1].isalnum()
        and chunk.text[end].isalnum()
    ):
        end -= 1
    key = evidence_key(chunk.doc_id, chunk.chunk_id, start, end)
    return Evidence(
        key,
        chunk.doc_id,
        chunk.chunk_id,
        chunk.logical_segment_id,
        chunk.heading_path,
        chunk.pages,
        chunk.source_block_ids,
        chunk.text[start:end],
        start,
        end,
    )


def verify(corpus: Corpus, ev: Evidence) -> AuditFinding:
    doc = corpus.documents.get(ev.doc_id)
    chunk = doc.chunks.get(ev.chunk_id) if doc else None
    if (
        ev.evidence_id != evidence_key(ev.doc_id, ev.chunk_id, ev.start, ev.end)
        or (ev.edition and (doc is None or ev.edition != doc.edition))
        or chunk is None
        or ev.logical_segment_id != chunk.logical_segment_id
        or ev.logical_segment_id not in doc.segments
        or (ev.section_heading and ev.section_heading != root(chunk))
        or any(
            q.source_field not in {"heading_path", "quote"}
            or not q.cue
            or q.cue not in getattr(ev, q.source_field)
            for q in ev.qualifications
        )
        or ev.pages != chunk.pages
        or ev.heading_path != chunk.heading_path
        or ev.source_block_ids != chunk.source_block_ids
        or not 0 <= ev.start < ev.end <= len(chunk.text)
        or ev.quote != chunk.text[ev.start : ev.end]
    ):
        raise DataError(f"Evidence failed source verification: {ev.evidence_id}")
    if ev.article is not None:
        seg = doc.segments[ev.logical_segment_id]
        number = seg.number
        leaf = HEADING_NUMBER.match(ev.heading_path.split(">")[-1].strip())
        if number is None and leaf:
            number = leaf[1]
        while number is None and seg.parent is not None:
            seg = doc.segments[seg.parent]
            if seg.role != "part":
                number = seg.number
        if ev.article != number:
            raise DataError(f"Article mismatch: {ev.evidence_id}")
    return AuditFinding(ev.evidence_id, "provenance_verified", "not_checked")


class Engine:
    def __init__(
        self,
        corpus: Corpus,
        retriever: Retriever | None = None,
        *,
        planner: QueryPlanner | None = None,
        expansion_depth: int = 1,
    ):
        self.corpus = corpus
        self.retriever = (
            retriever if retriever is not None else ContractRetriever(expansion_depth)
        )
        self.planner = planner or DeterministicPlanner()

    def compare(
        self, question: str, documents: list[str], k: int = 3
    ) -> ComparisonResult:
        started = perf_counter()
        if len(documents) < 2 or len(set(documents)) != len(documents):
            raise ValueError(
                "Select at least two distinct document IDs without duplicates"
            )
        unknown = set(documents) - self.corpus.documents.keys()
        if unknown:
            raise ValueError(
                f"Unknown documents {sorted(unknown)}. Available: {list(self.corpus.documents)}"
            )
        if k < 1:
            raise ValueError("top-k must be positive")
        selected = [self.corpus.documents[d] for d in documents]
        query = self.planner.plan(question, selected)
        evidence = {}
        audit = []
        items = []
        retrieval_seconds = 0.0
        for doc in selected:
            before = perf_counter()
            hits = self.retriever.search(doc, query, k)
            retrieval_seconds += perf_counter() - before
            candidates = []
            # Retain the entire selected source chunk so nearby exceptions and
            # schedule wording stay inspectable, including referenced anchors.
            passages = {
                hit.chunk.chunk_id: evidence_for(hit.chunk, query, full_chunk=True)
                for hit in hits
            }
            for rank, hit in enumerate(hits, 1):
                ev = passages[hit.chunk.chunk_id]
                tags, qualifications = qualify(hit.chunk, ev.quote)
                ev = replace(
                    ev,
                    edition=doc.edition,
                    article=hit.article,
                    section_heading=root(hit.chunk),
                    classifications=tags,
                    qualifications=qualifications,
                    retrieval_reason=hit.reason,
                    related_evidence=tuple(
                        EvidenceLink(passages[cid].evidence_id, relation)
                        for cid, relation in hit.related
                    ),
                    reference_notes=hit.reference_notes,
                )
                if ev.doc_id != doc.doc_id or ev.evidence_id in evidence:
                    raise DataError(
                        "Retriever returned duplicate or out-of-scope evidence"
                    )
                audit.append(verify(self.corpus, ev))
                evidence[ev.evidence_id] = replace(ev, provenance=audit[-1].provenance)
                candidates.append(Candidate(rank, round(hit.score, 6), ev.evidence_id))
            query_notes = getattr(self.retriever, "query_notes", None)
            review_notes = list(query_notes(doc, query)) if query_notes else []
            observed = {
                role
                for ev in passages.values()
                for role in evidence[ev.evidence_id].classifications
            }
            for task in query.investigations:
                role = "coverage" if task == "insured_events" else task
                if role not in observed:
                    review_notes.append(
                        f"No {task} cue identified in the selected evidence."
                    )
            items.append(
                ComparisonItem(
                    doc.doc_id,
                    doc.insurer,
                    doc.product,
                    doc.edition,
                    "needs_review" if hits else "insufficient_evidence",
                    "not_established",
                    candidates,
                    [],
                    tuple(review_notes),
                )
            )
        extract_started = perf_counter()
        facts = extract_facts(list(evidence.values()))
        conflicts = detect_conflicts(facts)
        disputed = {key for conflict in conflicts for key in conflict.fact_ids}
        facts = [
            replace(f, review_status="needs_review") if f.fact_id in disputed else f
            for f in facts
        ]
        for item in items:
            local = [f for f in facts if f.doc_id == item.doc_id]
            item.contract_fact_ids = tuple(f.fact_id for f in local)
            if any(f.review_status == "established" for f in local):
                item.product_fact_status = "product_facts_available"
        comparison_started = perf_counter()
        comparisons, relationships = compare_products(
            query, selected, facts, list(evidence.values())
        )
        return ComparisonResult(
            self.corpus.revision,
            query,
            "product_facts_available"
            if any(f.review_status == "established" for f in facts)
            else "needs_review",
            items,
            list(evidence.values()),
            audit,
            [
                "Contractual roles and relationships are retrieval hypotheses. Review the governing wording and linked qualifications.",
                "Customer-specific coverage and optional activation are unknown without the policy schedule.",
                "Pages and blocks locate the source chunk. Exact quote-level pages may be unknown.",
                "Semantic support has not been checked.",
                *self.corpus.warnings,
            ],
            {
                "retrieval_seconds": retrieval_seconds,
                "extraction_seconds": comparison_started - extract_started,
                "comparison_seconds": perf_counter() - comparison_started,
                "wall_seconds": perf_counter() - started,
            },
            facts,
            conflicts,
            comparisons,
            relationships,
        )

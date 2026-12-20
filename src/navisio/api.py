"""HTTP API for a front end.

Run from the repository root::

    .venv/bin/pip install -e '.[api]'
    .venv/bin/navisio-api                      # http://127.0.0.1:8000, docs at /docs

Environment variables:

* ``NAVISIO_REGISTRY``: registry JSON (default ``data/document_registry.json``).
  Point it at a registry whose entries use ``source`` to read the knowledge
  base directly (see ``data/kb_registry.example.json``).
* ``NAVISIO_CORS_ORIGINS``: comma-separated origins allowed to call the API
  (default: local Vite/React/Next dev servers).

The OpenAPI schema at ``/openapi.json`` is the contract for front-end code
generation.  Field-level documentation lives on the models below.
"""

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .service import API_VERSION, Service, ServiceError

DEFAULT_ORIGINS = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5173"


class Open(BaseModel):
    """Models keep unknown fields so the API never drops engine output."""

    model_config = ConfigDict(extra="allow")


class DocumentInfo(BaseModel):
    doc_id: str = Field(description="Canonical document id used in every other field")
    aliases: list[str] = Field(description="Other accepted names for this document")
    insurer: str
    product: str
    edition: str
    segments: int
    chunks: int
    has_pdf: bool = Field(
        description="True when GET /documents/{doc_id}/pdf serves the source PDF"
    )


class Health(BaseModel):
    status: Literal["ok"]
    api_version: str
    corpus_revision: str = Field(description="SHA-256 of the loaded inputs")
    documents: int
    warnings: list[str]
    modes: list[str] = Field(
        default=["fast"],
        description="Analysis modes this server accepts (hybrid/max need NAVISIO_MAX=1)",
    )
    ingest: bool = Field(
        default=False, description="True when POST /api/v1/documents is enabled"
    )


class AnalyzeRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        examples=[
            "Compare when Zurich and Allianz suspend coverage after a missed premium instalment."
        ],
    )
    documents: list[str] = Field(
        min_length=2,
        description="Two or more document ids or aliases from GET /documents",
        examples=[["zurich_impresa_2023", "allianz_impresa_sicura_2026"]],
    )
    top_k: int = Field(
        14, ge=1, le=50, description="Passages per document, expansions included"
    )
    expansion_depth: int = Field(
        2, ge=0, le=8, description="Reference hops from selected passages"
    )
    mode: Literal["fast", "hybrid", "max"] = Field(
        "fast",
        description=(
            "fast: rules only (CPU). hybrid: rule-chosen articles where the rules recognise the topic, neural "
            "search elsewhere, model answer grounded on rule-checked facts. max: neural search for every "
            "document. hybrid and max need a server started with NAVISIO_MAX=1."
        ),
    )
    include_supplement: bool = Field(
        True, description="Add the review-only supplement (never merged into facts)"
    )


class EvidenceItem(Open):
    evidence_id: str = Field(description="Run-scoped id; facts and comparisons cite it")
    doc_id: str
    chunk_id: str
    heading_path: str
    section: str | None = None
    article: str | None = None
    pages: list[int] = Field(
        description="1-based physical PDF pages of the whole chunk"
    )
    quote: str = Field(description="Exact source text; equals chunk.text[start:end]")
    start: int
    end: int
    roles: list[str] = []
    retrieval_reason: str | None = None


class ComparisonSide(Open):
    doc_id: str
    product: str
    values: list[str] = []
    fact_ids: list[str] = []
    evidence_ids: list[str] = []


class Comparison(Open):
    comparison_id: str | None = None
    section: str
    concept: str
    outcome: str = Field(
        description="same, different, conditional_difference, not_comparable, insufficient_evidence, ..."
    )
    verification_status: str = Field(
        description="requires_review, missing_qualification, insufficient_evidence or contradicted"
    )
    explanation: str
    products: list[ComparisonSide]
    unresolved: list[str] = []


class Fact(Open):
    fact_id: str
    doc_id: str
    concept: str
    fact_type: str | None = None
    wording: str = Field(description="Exact contractual wording")
    normalized_value: str | None = None
    article: str | None = None
    pages: list[int] = []
    governing_evidence_id: str
    review_status: str
    customer_applicability: str | None = None
    assessment: str | None = Field(
        None, description="Rule-based verification status of this fact"
    )


class ReviewSupplement(Open):
    notice: str
    calculations_markdown: str | None = None
    candidate_facts: list[dict[str, Any]] = Field(
        description="Candidates with review_status needs_review; not established facts"
    )
    continuations: list[EvidenceItem] = Field(
        description="Extra source passages for review"
    )
    markdown: str | None = None


class AnalyzeResponse(Open):
    api_version: str
    question: str
    documents: list[DocumentInfo]
    query: dict[str, Any] = Field(
        description="Interpreted sections, topics and search terms"
    )
    comparisons: list[Comparison]
    relationships: list[dict[str, Any]]
    facts: list[Fact] = Field(description="Established deterministic facts")
    evidence: list[EvidenceItem]
    review_supplement: ReviewSupplement | None
    report_markdown: str = Field(
        description="Human-readable report, supplement appended"
    )
    limitations: list[str]
    human_reviewed: bool
    corpus_revision: str
    settings: dict[str, Any]
    seconds: float
    report: dict[str, Any] = Field(
        description="Summary lines and side-by-side tables (see navisio.report)"
    )


class Chunk(BaseModel):
    doc_id: str
    chunk_id: str
    logical_segment_id: str
    heading_path: str
    text: str
    pages: list[int]


def create_app(
    registry: str | Path | None = None, origins: str | None = None
) -> FastAPI:
    service = Service(
        registry or os.environ.get("NAVISIO_REGISTRY", "data/document_registry.json")
    )
    app = FastAPI(
        title="Navisio comparison engine",
        version=API_VERSION,
        description=(
            "Source-linked comparison of insurance policy editions. Every fact and"
            " comparison cites evidence ids whose quotes are exact source text."
            " Outputs are machine-generated and not reviewed by a person."
        ),
    )
    allowed = [
        o.strip()
        for o in (
            origins or os.environ.get("NAVISIO_CORS_ORIGINS", DEFAULT_ORIGINS)
        ).split(",")
        if o.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.service = service
    if os.environ.get("NAVISIO_MAX") == "1":
        # Hybrid / max modes: models load once at start-up (GPU recommended).
        from .neural.answer import LLM_MODEL, AnswerWriter
        from .neural.retrieval import (
            EMBED_MODEL,
            RERANK_MODEL,
            NeuralRanker,
            STEmbedder,
            STReranker,
        )

        device = os.environ.get("NAVISIO_DEVICE") or None
        ranker = NeuralRanker(
            STEmbedder(os.environ.get("NAVISIO_EMBED", EMBED_MODEL), device=device),
            STReranker(os.environ.get("NAVISIO_RERANK", RERANK_MODEL), device=device),
        )
        ranker.warm(service.corpus, list(service.corpus.documents))
        writer = (
            None
            if os.environ.get("NAVISIO_LLM") == "none"
            else AnswerWriter(os.environ.get("NAVISIO_LLM", LLM_MODEL))
        )
        service.enable_max(ranker, writer)

    def fail(exc: ServiceError):
        status = 404 if str(exc).startswith("Unknown") else 422
        raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.get("/api/v1/health", response_model=Health)
    def health():
        return Health(
            status="ok",
            api_version=API_VERSION,
            corpus_revision=service.corpus.revision,
            documents=len(service.corpus.documents),
            warnings=service.corpus.warnings,
            modes=["fast"]
            + (
                ["hybrid", "max"]
                if getattr(service, "ranker", None) is not None
                else []
            ),
            ingest=os.environ.get("NAVISIO_ALLOW_INGEST") == "1",
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo():
        """Minimal demo front end (pick policies, ask, read the report)."""
        from .demo import PAGE

        return HTMLResponse(PAGE)

    @app.get("/api/v1/documents", response_model=list[DocumentInfo])
    def documents():
        return service.documents()

    @app.post("/api/v1/analyze", response_model=AnalyzeResponse)
    def analyze(request: AnalyzeRequest):
        try:
            return service.analyze(
                request.question,
                request.documents,
                top_k=request.top_k,
                expansion_depth=request.expansion_depth,
                include_supplement=request.include_supplement,
                mode=request.mode,
            )
        except ServiceError as exc:
            fail(exc)

    @app.post("/api/v1/report", response_class=HTMLResponse)
    def report(request: AnalyzeRequest, format: Literal["html", "md"] = "html"):
        """The same analysis as /analyze, rendered as an HTML page or Markdown."""
        from .report import to_html, to_markdown

        try:
            result = service.analyze(
                request.question,
                request.documents,
                top_k=request.top_k,
                expansion_depth=request.expansion_depth,
                include_supplement=request.include_supplement,
                mode=request.mode,
            )
        except ServiceError as exc:
            fail(exc)
        if format == "md":
            return PlainTextResponse(
                to_markdown(result["report"]), media_type="text/markdown"
            )
        return HTMLResponse(to_html(result["report"]))

    @app.post("/api/v1/documents", response_model=dict)
    def add_document(
        file: UploadFile = File(..., description="Policy PDF or Parsing parser JSON"),  # noqa: B008 - FastAPI idiom
        insurer: str = Form(...),
        product: str = Form(...),
        edition: str = Form(...),
        doc_id: str | None = Form(None),
        parser: Literal["pymupdf", "full"] = Form("pymupdf"),
    ):
        """Run the knowledge-base pipeline on an uploaded document and register it.

        Enabled only when NAVISIO_ALLOW_INGEST=1 and NAVISIO_PARSING_DIR points to a Parsing checkout.
        """
        import tempfile

        from .ingest import IngestError, ingest

        if os.environ.get("NAVISIO_ALLOW_INGEST") != "1":
            raise HTTPException(
                status_code=403,
                detail="Document upload is disabled (set NAVISIO_ALLOW_INGEST=1)",
            )
        parsing = os.environ.get("NAVISIO_PARSING_DIR")
        if not parsing:
            raise HTTPException(
                status_code=500, detail="NAVISIO_PARSING_DIR is not set"
            )
        name = Path(file.filename or "upload").name
        if Path(name).suffix.lower() not in (".pdf", ".json"):
            raise HTTPException(
                status_code=422, detail="Upload a .pdf or a parser .json"
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(file.file.read())
            try:
                with service._lock:
                    result = ingest(
                        path,
                        Path(parsing),
                        service.registry,
                        insurer=insurer,
                        product=product,
                        edition=edition,
                        doc_id=doc_id,
                        parser=parser,
                    )
                    service.reload()
            except IngestError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return result

    @app.get("/api/v1/documents/{doc_id}/chunks/{chunk_id:path}", response_model=Chunk)
    def chunk(doc_id: str, chunk_id: str):
        try:
            return service.chunk(doc_id, chunk_id)
        except ServiceError as exc:
            fail(exc)

    @app.get("/api/v1/documents/{doc_id}/pdf", response_class=FileResponse)
    def pdf(doc_id: str):
        try:
            doc_id = service.resolve([doc_id])[0]
        except ServiceError as exc:
            fail(exc)
        path = service.pdfs.get(doc_id)
        if path is None or not path.exists():
            raise HTTPException(
                status_code=404, detail=f"No PDF registered for {doc_id}"
            )
        return FileResponse(path, media_type="application/pdf", filename=path.name)

    return app


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the Navisio comparison API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--registry", default=None)
    args = parser.parse_args()
    uvicorn.run(create_app(args.registry), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

"""HTTP contract for the front end."""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from navisio.api import create_app

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["zurich_impresa_2023", "allianz_impresa_sicura_2026"]
Q04 = (
    "A customer misses a premium instalment after paying the first one. Compare when"
    " Zurich and Allianz suspend coverage. Would each remain active 20 full days after"
    " the missed due date, assuming no payment?"
)


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT / "data" / "document_registry.json"))


def test_health_and_documents(client):
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and health["documents"] == 2
    docs = {d["doc_id"]: d for d in client.get("/api/v1/documents").json()}
    assert set(docs) == {"zurich_impresa_cga", "allianz_impresa_sicura_2026"}
    assert "zurich_impresa_2023" in docs["zurich_impresa_cga"]["aliases"]
    assert all(d["has_pdf"] for d in docs.values())


def test_analyze_links_every_identifier_to_exact_evidence(client):
    body = client.post(
        "/api/v1/analyze", json={"question": Q04, "documents": DOCS}
    ).json()
    ledger = {e["evidence_id"]: e for e in body["evidence"]}
    assert body["human_reviewed"] is False
    for fact in body["facts"]:
        assert fact["governing_evidence_id"] in ledger
        assert fact["wording"] in ledger[fact["governing_evidence_id"]]["quote"]
    for row in body["comparisons"]:
        for side in row["products"]:
            assert set(side["evidence_ids"]) <= set(ledger)
    for e in body["evidence"]:
        chunk = client.get(
            f"/api/v1/documents/{e['doc_id']}/chunks/{e['chunk_id']}"
        ).json()
        assert chunk["text"][e["start"] : e["end"]] == e["quote"]
    review = body["review_supplement"]
    assert review and "30" in review["calculations_markdown"]
    assert "election unknown" in review["calculations_markdown"]


def test_supplement_can_be_disabled_without_changing_facts(client):
    on = client.post(
        "/api/v1/analyze", json={"question": Q04, "documents": DOCS}
    ).json()
    off = client.post(
        "/api/v1/analyze",
        json={"question": Q04, "documents": DOCS, "include_supplement": False},
    ).json()
    assert off["review_supplement"] is None
    assert on["facts"] == off["facts"] and on["comparisons"] == off["comparisons"]


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"question": "", "documents": DOCS}, 422),
        ({"question": "x", "documents": DOCS[:1]}, 422),
        ({"question": "x", "documents": ["zurich_impresa_2023", "nope"]}, 404),
        ({"question": "x", "documents": DOCS, "top_k": 0}, 422),
    ],
)
def test_invalid_requests(client, payload, status):
    assert client.post("/api/v1/analyze", json=payload).status_code == status


def test_pdf_and_unknown_chunk(client):
    pdf = client.get("/api/v1/documents/allianz_impresa_sicura_2026/pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert (
        client.get(
            "/api/v1/documents/allianz_impresa_sicura_2026/chunks/none"
        ).status_code
        == 404
    )


def test_openapi_schema_is_published(client):
    schema = client.get("/openapi.json").json()
    assert "/api/v1/analyze" in schema["paths"]
    assert "AnalyzeResponse" in schema["components"]["schemas"]


def test_report_endpoint_returns_html_and_markdown(client):
    payload = {"question": Q04, "documents": DOCS}
    page = client.post("/api/v1/report", json=payload)
    assert (
        page.status_code == 200
        and "text/html" in page.headers["content-type"]
        and "<table>" in page.text
    )
    md = client.post("/api/v1/report?format=md", json=payload)
    assert md.status_code == 200 and md.text.startswith("# Policy comparison")


def test_document_upload_is_disabled_by_default(client, monkeypatch):
    monkeypatch.delenv("NAVISIO_ALLOW_INGEST", raising=False)
    r = client.post(
        "/api/v1/documents",
        files={"file": ("p.pdf", b"%PDF-1.4")},
        data={"insurer": "X", "product": "Y", "edition": "Z"},
    )
    assert r.status_code == 403


def test_demo_page_and_modes(client):
    page = client.get("/")
    assert (
        page.status_code == 200
        and "Navisio" in page.text
        and "/api/v1/report?format=html" in page.text
    )
    assert "<script src=" not in page.text  # self-contained, works offline
    health = client.get("/api/v1/health").json()
    assert health["modes"] == ["fast"] and health["ingest"] is False
    r = client.post(
        "/api/v1/analyze",
        json={
            "question": "Snow?",
            "documents": ["zurich", "allianz"],
            "mode": "hybrid",
        },
    )
    assert r.status_code == 422 and "not enabled" in r.text

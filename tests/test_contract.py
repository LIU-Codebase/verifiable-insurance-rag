import csv
from dataclasses import replace
from pathlib import Path

import pytest

from navisio.adapter import Corpus, load_registry
from navisio.contract import ContractRetriever
from navisio.engine import Engine, verify
from navisio.models import Chunk, Document, Segment
from navisio.planning import DeterministicPlanner


def document(name, provisions):
    segments, chunks = {}, {}
    for page, (heading, number, body) in enumerate(provisions, 1):
        sid, cid = f"s{page}", f"c{page}"
        segments[sid] = Segment(sid, name, None, "article", body, (page,), (), number)
        chunks[cid] = Chunk(cid, sid, name, heading, body, (page,), ())
    return Document(name, name, name, "edition A", segments, chunks)


def compare(rows, question, depth=2, k=10):
    docs = {name: document(name, rows) for name in ("one", "two")}
    corpus = Corpus(docs, "synthetic", [])
    result = Engine(corpus, expansion_depth=depth).compare(question, list(docs), k)
    for ev in result.evidence:
        assert verify(corpus, ev).provenance == ev.provenance == "provenance_verified"
        assert ev.edition == "edition A" and ev.semantic_support == "not_checked"
        for cue in ev.qualifications:
            assert cue.cue in getattr(ev, cue.source_field)
        for link in ev.related_evidence:
            assert any(
                t.evidence_id == link.evidence_id and t.doc_id == ev.doc_id
                for t in result.evidence
            )
    return [e for e in result.evidence if e.doc_id == "one"]


def test_governing_section_bilingual_ranking_and_optional_context():
    rows = [
        ("RCT > Property damage and fire", "11", "Basic fire coverage. " * 12),
        (
            "Incendio > Oggetto dell’assicurazione",
            "15",
            "È assicurato il danno diretto.",
        ),
        (
            "Incendio > Garanzie opzionali",
            "16",
            "Opera solo se espressamente richiamata in Polizza.",
        ),
    ]
    ev = compare(rows, "basic fire coverage", k=2)
    assert [x.article for x in ev] == ["15", "16"]
    assert "optional_guarantee" in ev[1].classifications
    assert {"activation_language", "schedule_reference"} <= {
        q.kind for q in ev[1].qualifications
    }
    assert ev[0].related_evidence[0].relation == "same-section investigation"


CHAIN = [
    ("Generali > Innesco", "50", "Segnale. Vedi art. 61."),
    ("Furto > Esclusioni", "61", "Sono esclusi i beni mobili. Si veda il punto 72."),
    (
        "Furto > Deroga",
        "72",
        "A parziale deroga dell’articolo 61 sono ammesse le casse.",
    ),
]


@pytest.mark.parametrize(
    ("depth", "articles"),
    [(0, ["50"]), (1, ["50", "61"]), (2, ["50", "61", "72"]), (8, ["50", "61", "72"])],
)
def test_bounded_cross_section_expansion_and_cycles(depth, articles):
    ev = compare(CHAIN, "segnale", depth)
    assert [e.article for e in ev] == articles
    if depth >= 2:
        assert (
            "exclusion" in ev[1].classifications
            and "exception" in ev[2].classifications
        )
        assert ev[1].related_evidence[0].evidence_id == ev[2].evidence_id


def test_explicit_article_request_and_budget():
    ev = compare(CHAIN, "article 50", k=1)
    assert ev[0].article == "50"
    assert any("budget" in msg for msg in ev[0].reference_notes)


def test_missing_and_ambiguous_references_reported():
    rows = [
        ("Principale", "17", "Segnale. Art. 77 e 88."),
        ("Furto > Bene", "88", "Parte prima."),
        ("Incendio > Bene", "88", "Parte seconda."),
    ]
    ev = compare(rows, "segnale")
    assert len(ev) == 1
    assert set(ev[0].reference_notes) == {"Missing article 77", "Ambiguous article 88"}
    assert not ev[0].related_evidence


def test_quoted_term_and_reverse_exception():
    rows = [
        ("Furto > Esclusioni", "31", "Segnale. Sono esclusi i “Campioni”."),
        ("Glossario > Campioni", None, "Esemplari dimostrativi."),
        (
            "Furto > Fiere",
            "32",
            "In deroga all’articolo 31, si applicano condizioni diverse.",
        ),
    ]
    ev = compare(rows, "segnale")
    assert {e.article for e in ev} == {"31", "32", None}
    assert {l.relation for l in ev[0].related_evidence} == {
        "glossary entry for Campioni",
        "possible exception citing article 31",
    }


def test_planner_is_replaceable_and_exposes_checks():
    docs = {key: document(key, CHAIN) for key in ["one", "two"]}
    planner = DeterministicPlanner()
    plan = planner.plan(
        "business interruption triggers, notification deadlines and indemnity formula",
        list(docs.values()),
    )
    assert set(plan.investigations) >= {
        "condition",
        "notification_requirement",
        "indemnity_formula",
    }

    class CustomPlanner:
        def plan(self, question, documents):
            return replace(planner.plan("segnale", documents), question=question)

    result = Engine(Corpus(docs, "x", []), planner=CustomPlanner()).compare(
        "custom", list(docs)
    )
    assert result.evidence[0].article == "50"


def test_depth_guard():
    with pytest.raises(ValueError, match="expansion-depth"):
        ContractRetriever(9)


def test_real_coverage_investigation():
    project = Path(__file__).resolve().parents[1]
    corpus = load_registry(project / "data/document_registry.json")
    with (project / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as f:
        question = next(
            r["question_en"]
            for r in csv.DictReader(f)
            if r["question_id"] == "BIZ-DEV-01"
        )
    result = Engine(corpus, expansion_depth=2).compare(
        question, list(corpus.documents), k=7
    )
    for item in result.side_by_side:
        ev = [e for e in result.evidence if e.doc_id == item.doc_id]
        assert all("incendio" in e.section_heading.lower() for e in ev[:3])
        assert {"coverage", "exclusion"} <= {
            c for e in ev[:3] for c in e.classifications
        }
        assert any("eventi assicurati" in e.heading_path.lower() for e in ev)
        assert all("vendor" not in e.heading_path.lower() for e in ev)
        assert all(verify(corpus, e).semantic_support == "not_checked" for e in ev)
        assert any(e.related_evidence for e in ev)
        assert item.status == "needs_review" and not item.facts


def test_ambiguous_query_has_document_diagnostic():
    rows = [("Incendio", "14", "Parte prima"), ("Furto", "14", "Parte seconda")]
    docs = {key: document(key, rows) for key in ("one", "two")}
    result = Engine(Corpus(docs, "x", [])).compare("Article 14", list(docs))
    assert not result.evidence
    assert all(
        "Ambiguous article 14" in item.review_notes[0] for item in result.side_by_side
    )

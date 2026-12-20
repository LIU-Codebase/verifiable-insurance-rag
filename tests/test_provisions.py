"""Governing-provision layer: activation from document structure, exact quotes, no overreach."""

from pathlib import Path

import pytest

from navisio.adapter import load_registry
from navisio.models import Chunk, Document, Segment
from navisio.supplement import provisions

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["zurich_impresa_cga", "allianz_impresa_sicura_2026"]


@pytest.fixture(scope="module")
def corpus():
    return load_registry(ROOT / "data" / "document_registry.json")


def by_doc(found):
    return {d["doc_id"]: d for d in found["documents"]}


def every_quote(found):
    for d in found["documents"]:
        for p in d["provisions"]:
            if p["opening"]:
                yield p["opening"]
            yield from (f["source"] for f in p["figures"])
        yield from (e["source"] for e in d["exclusions"])


def test_quotes_are_exact_chunk_spans(corpus):
    for q in (
        "Is snow-load collapse covered?",
        "Are electrical surges covered?",
        "Within how many days must a theft be notified?",
    ):
        found = provisions.find(corpus, DOCS, q)
        for quote in every_quote(found):
            chunk = corpus.documents[quote["doc_id"]].chunks[quote["chunk_id"]]
            assert chunk.text[quote["start"] : quote["end"]] == quote["quote"]


def test_optional_block_and_exclusion_buy_back(corpus):
    d = by_doc(
        provisions.find(
            corpus, DOCS, "If snow makes the roof collapse, are we covered?"
        )
    )
    z, a = d["zurich_impresa_cga"], d["allianz_impresa_sicura_2026"]
    assert (
        z["provisions"][0]["activation"] == "optional"
    )  # heading: operanti solo se richiamate
    assert a["status"] == "excluded_unless_optional_selected"
    assert a["provisions"][0]["derogates"] == {
        "article": "2.5",
        "letter": "b",
        "letters": ["b"],
    }
    assert a["exclusions"][0]["letter"] == "b" and a["exclusions"][0]["bought_back_by"]


def test_exclusion_without_buy_back_is_not_called_optional(corpus):
    a = by_doc(
        provisions.find(corpus, DOCS, "Are earthquake losses covered automatically?")
    )["allianz_impresa_sicura_2026"]
    assert a["status"] == "excluded_in_general_terms"
    assert not any(e["bought_back_by"] for e in a["exclusions"])


def test_procedural_questions_do_not_report_exclusions(corpus):
    for d in provisions.find(corpus, DOCS, "How many days to notify a burglary?")[
        "documents"
    ]:
        assert d["exclusions"] == [] and d["status"] == "provision_found"


def test_no_concept_no_output(corpus):
    assert provisions.find(corpus, DOCS, "Tell me something nice") is None


def synthetic(texts):
    """A tiny document: (number, role, heading, text) rows in reading order."""
    segs, chunks = {}, {}
    for i, (number, role, heading, text) in enumerate(texts):
        sid = f"s{i}"
        segs[sid] = Segment(sid, "opal", None, role, text, (1,), (f"b{i}",), number)
        chunks[sid + "::1"] = Chunk(
            sid + "::1",
            sid,
            "opal",
            "2. SEZIONE DANNI > " + heading,
            text,
            (1,),
            (f"b{i}",),
        )
    doc = Document("opal", "Opal", "Opal Impresa", "2026", segs, chunks)
    return type("C", (), {"documents": {"opal": doc}})()


def test_lowercase_cross_reference_does_not_close_an_optional_block():
    c = synthetic(
        [
            (
                "2.5",
                "article",
                "Art. 2.5 - Esclusioni",
                "Sono esclusi i danni: b) sovraccarico neve;\n\nGARANZIE AGGIUNTIVE OPZIONALI\nsempreché siano state richiamate nella Scheda di Polizza.",
            ),
            (
                "2.8",
                "article",
                "Art. 2.8 - Merci presso terzi",
                "Vedi le Norme in caso di Sinistro della presente Sezione.",
            ),
            (
                "2.9",
                "article",
                "Art. 2.9 - Sovraccarico neve",
                "A parziale deroga dell'articolo 2.5 lettera b) l'Impresa indennizza i crolli da neve.",
            ),
            (
                "2.10",
                "article",
                "Art. 2.10 - Obblighi",
                "Testo.\n\nNORME IN CASO DI SINISTRO",
            ),
            (
                "2.11",
                "article",
                "Art. 2.11 - Neve sui tetti",
                "La garanzia vale per la neve.",
            ),
        ]
    )
    d = by_doc(provisions.find(c, ["opal"], "Is snow load covered?"))["opal"]
    acts = {p["article"]: p["activation"] for p in d["provisions"]}
    assert acts["2.9"] == "optional"
    assert acts.get("2.11", "none_detected") == "none_detected"


def test_derogation_citing_two_letters_buys_back_both():
    from navisio.supplement.provisions import derogation

    d = derogation(
        'A parziale deroga di quanto disposto dall\'articolo 2.5 - "Le esclusioni", lettera a) e lettera b), della presente Sezione'
    )
    assert d == {"article": "2.5", "letter": None, "letters": ["a", "b"]}


def test_wind_carried_objects_are_not_goods_in_transit(corpus):
    a = by_doc(
        provisions.find(
            corpus,
            DOCS,
            "Are goods damaged during transport on our own vehicles covered?",
        )
    )["allianz_impresa_sicura_2026"]
    assert not any("vento" in e["source"]["quote"] for e in a["exclusions"])


def test_plural_letters_are_parsed():
    from navisio.supplement.provisions import derogation

    d = derogation(
        'A parziale deroga di quanto disposto dall\'articolo 2.5 - "Le esclusioni", lettere b) e c), della Sezione'
    )
    assert d["letters"] == ["b", "c"]


def test_condition_lead_in_carries_its_list_and_numbers_do_not_split(corpus):
    from navisio.supplement import provisions

    found = provisions.find(
        corpus,
        ["zurich_impresa_cga", "allianz_impresa_sicura_2026"],
        "Is accidental breakage of glass panes (lastre) covered, and are there excluded causes?",
    )
    z = next(d for d in found["documents"] if d["doc_id"] == "zurich_impresa_cga")
    lastre = next(p for p in z["provisions"] if p["article"] == "2.7.11")
    quotes = [c["source"]["quote"] for c in lastre["conditions"]]
    lead = next(q for q in quotes if "sono esclusi i danni" in q)
    assert lead.startswith("Oltre a quanto previsto al punto 2.9")  # not split at "2."
    assert (
        "Lucernari" in lead and "grandine" in lead
    )  # the list items, not just "sono esclusi i danni:"
    assert not any(
        a != b and a in b for a in quotes for b in quotes
    )  # no duplicated fragments

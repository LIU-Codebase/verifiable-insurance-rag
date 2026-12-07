import os
from dataclasses import replace
from pathlib import Path

import pytest
from test_contract import document

from navisio.adapter import load_registry
from navisio.contract import ContractRetriever
from navisio.models import Query
from navisio.semantic import (
    Fusion,
    HybridRanker,
    LocalEncoder,
    SegmentDiversity,
    VectorSearch,
    local_ranker,
)


def question(text, sections=()):
    return Query(text, sections, (), "lookup", (), tuple(text.lower().split()))


class Encoder:
    """Controlled synonym vectors isolate ranking mechanics from model quality."""

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(tuple(texts))
        return [
            (1, 0)
            if any(term in t.lower() for term in ("rift", "fenditura"))
            else (0, 1)
            for t in texts
        ]


def test_cross_language_anchor_and_explicit_link_keep_metadata_and_budget():
    doc = document(
        "mutual",
        [
            ("Trasporto > Patti", "51", "Una fenditura nel fasciame. Vedi art. 87."),
            ("Appendice > Restrizioni", "87", "Le merci deperibili sono escluse."),
        ],
    )
    q = question("hull rift")
    assert not ContractRetriever().search(doc, q, 2)
    enc = Encoder()
    retriever = ContractRetriever(ranker=HybridRanker(VectorSearch(enc)))
    a, b = retriever.search(doc, q, 2)
    assert (
        a.chunk == doc.chunks["c1"]
        and a.article == "51"
        and "vector rank 1" in a.reason
    )
    assert (
        b.article == "87"
        and (b.chunk.chunk_id, "explicit reference to article 87") in a.related
    )
    assert retriever.search(doc, q, 1)[0].chunk == a.chunk
    assert len(enc.calls) == 2
    other = document("other edition", [("Appendice", "1", "Una fenditura.")])
    assert retriever.search(other, q, 1)[0].chunk.doc_id == other.doc_id
    assert len(enc.calls) == 3


def test_semantic_candidates_cannot_cross_requested_liability_scope():
    doc = document(
        "guild",
        [
            ("RCP > Vendite", "51", "Fenditura."),
            ("RCT > Operazioni", "52", "Obblighi."),
        ],
    )
    q = question("rift", ("RCT",))
    assert not ContractRetriever(ranker=HybridRanker(VectorSearch(Encoder()))).search(
        doc, q, 2
    )


@pytest.mark.parametrize("bad", [[], [[0, 0]], [[float("nan")]], [[1], [1, 2]]])
def test_invalid_encoder_output_retains_baseline(bad):
    class Bad:
        def encode(self, texts):
            return bad

    doc = document(
        "mutual", [("Patti", "1", "Fenditura."), ("Obblighi", "2", "Altri casi.")]
    )
    q = question("fenditura")
    retriever = ContractRetriever(ranker=HybridRanker(VectorSearch(Bad())))
    assert retriever.search(doc, q, 2) == ContractRetriever().search(doc, q, 2)
    assert "unavailable" in next(retriever.query_notes(doc, q))


def test_missing_weights_preserve_real_fixture_result(tmp_path):
    corpus = load_registry(Path("data/document_registry.json"))
    doc = next(iter(corpus.documents.values()))
    q = question("grandine")
    ranker = local_ranker(tmp_path, Fusion(), False)
    assert ranker.error
    assert ContractRetriever(ranker=ranker).search(
        doc, q, 4
    ) == ContractRetriever().search(doc, q, 4)


def test_fusion_weights_and_optional_reranker():
    doc = document(
        "guild",
        [
            ("Magazzino", "1", "needle"),
            ("Trasporto", "2", "fenditura"),
            ("Trasporto", "3", "fenditura"),
        ],
    )
    doc.chunks["c3"] = replace(doc.chunks["c3"], logical_segment_id="s2")
    q = replace(question("rift"), terms=("needle",))
    index = VectorSearch(Encoder())
    assert HybridRanker(index, Fusion(0.1)).search(doc, q, 3)[0].chunk.chunk_id == "c1"
    ranked = HybridRanker(index, Fusion(10), SegmentDiversity()).search(doc, q, 3)
    assert [h.chunk.chunk_id for h in ranked] == ["c2", "c1", "c3"]


@pytest.mark.skipif(
    not os.getenv("NAVISIO_TEST_MODEL"), reason="Optional local encoder integration"
)
def test_local_multilingual_encoder_on_unfamiliar_wording():
    doc = document(
        "travel collective",
        [
            (
                "Prestazioni in viaggio",
                "12",
                "In caso di malattia lontano da casa rimborsiamo il trasporto sanitario per il rientro al domicilio.",
            ),
            (
                "Custodia bagagli",
                "13",
                "La perdita delle valigie deve essere segnalata al vettore in aeroporto.",
            ),
            (
                "Quote associative",
                "14",
                "La quota di adesione viene versata tramite bonifico.",
            ),
        ],
    )
    index = VectorSearch(LocalEncoder(Path(os.environ["NAVISIO_TEST_MODEL"])))
    assert (
        index.search(
            doc, "Does the plan pay for medical repatriation while travelling?", 1
        )[0].chunk.chunk_id
        == "c1"
    )

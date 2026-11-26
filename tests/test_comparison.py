import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from navisio.adapter import load_registry
from navisio.cli import export
from navisio.comparison import compare_products
from navisio.engine import Engine
from navisio.facts import extract_facts
from navisio.models import Document, Evidence, EvidenceLink, Query


def ev(doc, article, heading, body, section="Incendio", links=()):
    cid = doc + "/" + article
    return Evidence(
        cid,
        doc,
        cid,
        cid,
        section + " > Art. " + article + " - " + heading,
        (10,),
        (),
        body,
        0,
        len(body),
        "1",
        article,
        section,
        related_evidence=links,
        provenance="provenance_verified",
    )


def run(passages, topics=(), sections=("fire",)):
    docs = [Document(k, k, k, "1", {}, {}) for k in ("A", "B")]
    q = Query("test", sections, topics, "comparison", (), ())
    facts = extract_facts(passages)
    rows, rels = compare_products(q, docs, facts, passages)
    for row in rows:
        for side in row.products:
            assert all(
                any(
                    f.fact_id == fid
                    and f.doc_id == side.doc_id
                    and f.edition == side.edition
                    for f in facts
                )
                for fid in side.fact_ids
            )
            assert all(
                any(e.evidence_id == eid and e.doc_id == side.doc_id for e in passages)
                for eid in side.evidence_ids
            )
    return rows, rels, facts


def test_exact_letter_source_and_target():
    base = ev("A", "13", "Esclusioni", "a) acqua;\n\nb) gelo;\n\nc) vento.")
    other = ev(
        "A",
        "42",
        "Deroghe",
        "d) In deroga all’articolo 13(b), sono compresi i danni nei locali riscaldati.",
        links=(EvidenceLink(base.evidence_id, "explicit reference to article 13(b)"),),
    )
    _, relations, facts = run([base, other])
    (rel,) = relations
    assert (
        rel.source_article,
        rel.source_subclause,
        rel.target_article,
        rel.target_subclause,
    ) == ("42", "d", "13", "b")
    assert rel.resolution == "letter_anchor"
    assert base.quote[slice(*rel.target_span)].strip() == "b) gelo;"
    assert not next(f for f in facts if f.fact_type == "exclusion").related_exceptions


@pytest.mark.parametrize("target", ["a) acqua.", "b) primo;\n\nb) secondo."])
def test_missing_or_duplicate_letter_stays_unresolved(target):
    base = ev("A", "13", "Esclusioni", target)
    other = ev(
        "A",
        "42",
        "Deroghe",
        "In deroga all’articolo 13, lettera b), sono compresi i danni.",
        links=(EvidenceLink(base.evidence_id, "explicit reference to article 13"),),
    )
    foreign = ev("B", "13", "Esclusioni", "b) gelo.")
    (rel,) = run([base, other, foreign])[1]
    assert rel.resolution == "unresolved" and rel.evidence_ids == (other.evidence_id,)


def test_generic_inclusion_and_activation_do_not_leak_to_other_risks():
    auto = ev("A", "3", "Vento", "La garanzia Vento è sempre operante.")
    opt = ev(
        "B",
        "8",
        "Garanzia Vento",
        "La garanzia è operante solo se espressamente richiamata in Polizza.",
    )
    rows, _, _ = run([auto, opt], ("optional cover",))
    assert len(rows) == 1 and rows[0].outcome == "conditional_difference"
    assert rows[0].products[1].activation_evidence == (opt.evidence_id,)
    assert any("schedule" in gap for gap in rows[0].unresolved)
    renamed = replace(opt, heading_path=opt.heading_path.replace("Vento", "Grandine"))
    assert all(
        x.outcome == "insufficient_evidence"
        for x in run([auto, renamed], ("optional cover",))[0]
    )


def test_section_isolation_and_explicit_exclusion():
    rows, _, _ = run(
        [
            ev("A", "8", "Esclusioni", "Sono esclusi i danni da grandine."),
            ev("B", "6", "Esclusioni", "Sono esclusi i danni da grandine.", "R.C.P."),
        ],
        ("exclusions",),
    )
    assert rows[0].outcome == "insufficient_evidence" and rows[0].products[
        0
    ].values == ("explicitly_excluded",)
    assert not rows[0].products[1].fact_ids


@pytest.mark.parametrize(
    ("basis", "amount", "terms", "outcome"),
    [
        ("per sinistro", "2000", "", "not_comparable"),
        (
            "per anno assicurativo",
            "2000",
            " Garanzia sempre operante a primo rischio assoluto, senza franchigia né scoperto.",
            "not_comparable",
        ),
        (
            "per sinistro",
            "2000",
            " Garanzia sempre operante a valore intero, senza franchigia né scoperto.",
            "not_comparable",
        ),
        (
            "per sinistro",
            "2000",
            " Garanzia sempre operante a primo rischio assoluto, senza franchigia né scoperto.",
            "different",
        ),
        (
            "per sinistro",
            "1000",
            " Garanzia sempre operante a primo rischio assoluto, senza franchigia né scoperto.",
            "same",
        ),
    ],
)
def test_numeric_context(basis, amount, terms, outcome):
    a = ev(
        "A",
        "7",
        "Massimali",
        "Massimale per custodia: 1000 Euro per sinistro. Garanzia sempre operante a primo rischio assoluto, senza franchigia né scoperto.",
    )
    b = ev(
        "B", "9", "Massimali", f"Massimale per custodia: {amount} Euro {basis}.{terms}"
    )
    (row,) = run([a, b], ("limit",))[0]
    assert row.outcome == outcome
    assert run([a, b], ("limit",))[0][0] == row


def test_restricted_exclusion_never_overrides_section_grant():
    scope = ev(
        "A",
        "1",
        "Garanzia base",
        "Sono coperti tutti i rischi, tranne quelli espressamente esclusi.",
    )
    restricted = ev("A", "9", "Esclusioni", "Sono esclusi i danni da acqua.")
    restricted = replace(
        restricted, heading_path="Incendio > Estensione grandine > Esclusioni"
    )
    facts = extract_facts([scope, restricted])
    assert not facts[0].related_exclusions


def test_real_audit_and_comparison_exports(tmp_path):
    project = Path(__file__).resolve().parents[1]
    corpus = load_registry(project / "data/document_registry.json")
    with (project / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as f:
        q = next(csv.DictReader(f))["question_en"]
    engine = Engine(corpus, expansion_depth=2)
    r = engine.compare(q, list(corpus.documents), 12)
    assert len(r.comparisons) == 1 and r.comparisons[0].outcome == "different"
    assert {
        f.subclause for f in r.contract_facts if f.fact_type == "insured_event"
    } == set("abcdefghij")
    assert {
        f.doc_id for f in r.contract_facts if f.fact_type == "optional_guarantee"
    } == set(corpus.documents)
    assert any(
        x.target_subclause == "b" and x.resolution == "letter_anchor"
        for x in r.relationships
    )
    export(r, tmp_path)
    saved = (tmp_path / "comparisons.json").read_bytes()
    export(engine.compare(q, list(corpus.documents), 12), tmp_path)
    assert saved == (tmp_path / "comparisons.json").read_bytes()
    assert (
        json.loads(saved)["comparisons"]
        == json.loads((tmp_path / "result.json").read_text())["comparisons"]
    )


def test_named_exclusion_targets_only_the_referenced_letter():
    grant = ev("A", "31", "Gli eventi assicurati", "a) grandine;\n\nb) gelo.")
    exclusion = ev(
        "A",
        "37",
        "Esclusioni",
        "Sono esclusi i danni da gelo limitatamente all’articolo 31(b).",
        links=(EvidenceLink(grant.evidence_id, "explicit reference to article 31(b)"),),
    )
    _, rels, facts = run([grant, exclusion])
    (rel,) = rels
    assert (
        rel.relation == "scoped_exclusion"
        and rel.target_subclause == "b"
        and rel.resolution == "letter_anchor"
    )
    assert not next(f for f in facts if f.subclause == "a").related_exclusions


def test_foreign_currency_is_never_compared_as_euros():
    rows, _, _ = run(
        [
            ev("A", "1", "Limiti", "Massimale per custodia: 1000 Euro per sinistro."),
            ev("B", "1", "Limiti", "Massimale per custodia: 1000 USD per sinistro."),
        ],
        ("limit",),
    )
    assert rows[0].outcome == "insufficient_evidence"

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from navisio.adapter import DataError, load_registry
from navisio.cli import export
from navisio.engine import Engine
from navisio.facts import detect_conflicts, extract_facts, validate_fact
from navisio.models import Evidence, EvidenceLink


def passage(article, heading, text, doc="alpha", section="Beni", links=()):
    return Evidence(
        f"{doc}-{article}",
        doc,
        f"c{article}",
        f"s{article}",
        f"{section} > Art. {article} - {heading}",
        (8,),
        ("block",),
        text,
        0,
        len(text),
        edition="2020",
        article=article,
        section_heading=section,
        provenance="provenance_verified",
        related_evidence=links,
    )


def fixtures():
    scope = passage(
        "7",
        "Oggetto della garanzia",
        "Sono assicurati i danni causati dagli eventi elencati.",
    )
    events = passage(
        "8", "Eventi assicurati", "a) Grandine;\n\nb) Vento, purché diretto;"
    )
    return scope, events


def test_enumeration_with_binding():
    scope, events = fixtures()
    facts = extract_facts([scope, events])
    basis, first, second = facts
    assert (
        basis.normalized_value == "named_perils"
        and basis.interpretation == "rule_inference"
    )
    assert basis.supporting_evidence_ids == (scope.evidence_id, events.evidence_id)
    assert first.wording == "a) Grandine;" and "purché diretto" in second.wording
    assert first.applicable_conditions == (scope.evidence_id,)
    assert basis.semantic_verification == "not_checked"
    assert extract_facts([scope, events]) == facts and len(
        {f.fact_id for f in facts}
    ) == len(facts)


def test_isolated_reference_and_optional_branch_are_insufficient():
    scope, events = fixtures()
    events = replace(
        events, heading_path="Beni > Garanzie opzionali > Eventi assicurati"
    )
    basis = extract_facts([scope, events])[0]
    assert basis.review_status == "needs_review" and basis.normalized_value is None
    assert not extract_facts(
        [
            replace(
                scope,
                quote="Sono assicurati i danni non causati dagli eventi elencati.",
            )
        ]
    )
    assert not extract_facts(
        [replace(events, quote="Non sono assicurati:\n\na) Vento;")]
    )


@pytest.mark.parametrize(
    "change",
    [
        {"supporting_evidence_ids": ()},
        {"supporting_evidence_ids": ("alpha-7",)},
        {"related_exclusions": ("missing",)},
        {"activation_conditions": ("beta-7",)},
        {"pages": (1,)},
        {"article": "12"},
        {"wording": "invented"},
        {"normalized_value": "all_risks"},
    ],
)
def test_invalid_source_binding(change):
    scope, events = fixtures()
    foreign = replace(scope, evidence_id="beta-7", doc_id="beta")
    ledger = {e.evidence_id: e for e in [scope, events, foreign]}
    basis = extract_facts([scope, events])[0]
    with pytest.raises(DataError):
        validate_fact(replace(basis, **change), ledger)


def test_optional_condition_and_schedule_value():
    ev = passage(
        "13",
        "Garanzie facoltative",
        "Le garanzie sono operanti solo se espressamente richiamate in Polizza, nei limiti delle somme assicurate indicate in Polizza.",
    )
    activation, parameter = extract_facts([ev])
    assert (
        activation.review_status == "established"
        and activation.applicability == "contractual_condition"
    )
    assert (
        activation.customer_applicability
        == parameter.customer_applicability
        == "unknown"
    )
    assert parameter.normalized_value is None and parameter.dependencies == (
        "policy_schedule",
    )
    assert parameter.schedule_parameters == ("somme assicurate",)


def test_optional_heading_binding():
    ev = passage(
        "4", "Garanzie operanti solo se richiamate in Polizza", "Il limite è annuale."
    )
    (fact,) = extract_facts([ev])
    assert fact.wording_field == "heading_path" and fact.wording in ev.heading_path


def test_explicit_derogation_is_a_qualification():
    exc = passage("21", "Esclusioni", "Sono esclusi i danni da gelo.")
    der = passage(
        "28",
        "Gelo",
        "In deroga all’articolo 21, sono compresi i danni da gelo nei locali riscaldati.",
        links=(EvidenceLink(exc.evidence_id, "explicit reference to article 21"),),
    )
    facts = extract_facts([exc, der])
    assert facts[0].related_exceptions == (der.evidence_id,)
    assert facts[1].related_exclusions == (exc.evidence_id,)
    assert detect_conflicts(facts) == []
    unlinked = extract_facts([exc, replace(der, related_evidence=())])
    assert not unlinked[0].related_exceptions


def test_only_comparable_amounts_flagged():
    def amount(article, eur, basis="per sinistro", heading="Limiti", doc="alpha"):
        return passage(
            article, heading, f"Massimale per custodia: {eur} Euro {basis}.", doc=doc
        )

    rows = [
        amount("11", "2.000"),
        amount("12", "3.000"),
        amount("13", "4000", "per anno assicurativo"),
        amount("14", "120", heading="Esempio"),
        amount("11", "100", doc="beta"),
    ]
    facts = extract_facts(rows)
    (conflict,) = detect_conflicts(facts)
    assert conflict.evidence_ids == ("alpha-11", "alpha-12")
    assert {f.normalized_value for f in facts if f.fact_id in conflict.fact_ids} == {
        "2000.00",
        "3000.00",
    }
    assert not detect_conflicts(
        extract_facts([amount("11", "2.000"), amount("12", "2000,00")])
    )


def test_real_q01_export_integrity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    corpus = load_registry(root / "data/document_registry.json")
    with (root / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as file:
        question = next(
            q["question_en"]
            for q in csv.DictReader(file)
            if q["question_id"] == "BIZ-DEV-01"
        )
    result = Engine(corpus, expansion_depth=2).compare(
        question, list(corpus.documents), k=7
    )
    assert result.status == "product_facts_available"
    ledger = {e.evidence_id: e for e in result.evidence}
    bases = [f for f in result.contract_facts if f.fact_type == "coverage_basis"]
    assert {f.normalized_value for f in bases} == {"all_risks", "named_perils"}
    assert {f.doc_id for f in bases} == set(corpus.documents)
    for fact in result.contract_facts:
        validate_fact(fact, ledger)
        e = ledger[fact.governing_evidence_id]
        source = corpus.documents[fact.doc_id].chunks[e.chunk_id]
        assert fact.wording in (
            source.text if fact.wording_field == "quote" else source.heading_path
        )
        assert source.pages == fact.pages
    export(result, tmp_path)
    assert (
        json.loads((tmp_path / "facts.json").read_text())["facts"]
        == json.loads((tmp_path / "result.json").read_text())["contract_facts"]
    )


def test_unresolved_exception_and_unverified_source():
    ev = passage(
        "19", "Deroga", "In deroga all’articolo 42, sono assicurati i beni custoditi."
    )
    (fact,) = extract_facts([ev])
    assert fact.review_status == "needs_review"
    with pytest.raises(DataError, match="unverified"):
        extract_facts([replace(ev, provenance="not_checked")])


def test_non_governing_all_risks_label_and_negated_grant():
    ev = passage(
        "16", "Gli eventi assicurati", "Il prodotto è pubblicizzato come ALL RISKS."
    )
    assert not extract_facts([ev])
    assert not extract_facts(
        [
            replace(
                ev,
                quote="La compagnia indennizza i danni non causati da qualsiasi evento, qualunque ne sia la causa, salvo quanto escluso.",
            )
        ]
    )


def test_other_product_wording_and_singular_schedule_parameter():
    grant = passage(
        "31",
        "Garanzia base",
        "Sono coperti tutti i rischi, tranne quelli espressamente esclusi.",
    )
    clause = passage(
        "32", "Franchigia", "Si applica la franchigia indicata nella scheda di polizza."
    )
    basis, parameter = extract_facts([grant, clause])
    assert basis.normalized_value == "all_risks"
    assert parameter.schedule_parameters == ("franchigia",)

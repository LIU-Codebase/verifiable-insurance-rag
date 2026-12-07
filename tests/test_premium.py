import csv
from dataclasses import replace
from pathlib import Path

import pytest
from test_comparison import ev

from navisio.adapter import DataError, load_registry
from navisio.assessment import validate_links
from navisio.engine import Engine
from navisio.facts import extract_facts, validate_fact
from navisio.planning import DeterministicPlanner

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("question", "task"),
    [
        ("How long before an overdue premium causes a lapse?", "premium_suspension"),
        ("Qual è la maggiorazione del premio mensile?", "instalment_pricing"),
        ("What loading applies if I pay the premium monthly?", "instalment_pricing"),
    ],
)
def test_payment_routing(question, task):
    assert DeterministicPlanner().plan(question, []).investigations == (task,)


def test_ordered_loadings_follow_the_source_order():
    clause = ev(
        "Y",
        "19",
        "Versamento",
        "Il frazionamento mensile o bimestrale con una maggiorazione del premio rispettivamente del 0,8% e 1,7%.",
    )
    facts = extract_facts([clause])
    assert [(f.premium.frequency, f.premium.loading_percent) for f in facts] == [
        ("mensile", "0,8"),
        ("bimestrale", "1,7"),
    ]
    assert all(f.wording == clause.quote for f in facts)
    with pytest.raises(DataError):
        validate_fact(
            replace(facts[0], premium=facts[1].premium), {clause.evidence_id: clause}
        )


@pytest.mark.parametrize(
    "wording",
    [
        "Il frazionamento mensile o trimestrale con una maggiorazione del premio del 1% e 2%.",
        "Il frazionamento mensile o trimestrale con una maggiorazione del premio rispettivamente del 2%.",
        "Non puoi chiedere il frazionamento mensile con una maggiorazione del premio del 1%.",
        "Se il Contraente non paga la prima rata, l’assicurazione resta sospesa dalle ore 24 del 9° giorno dopo quello della scadenza.",
        "Se il Contraente non paga le rate successive, l’assicurazione non resta sospesa dalle ore 24 del 9° giorno dopo quello della scadenza.",
    ],
)
def test_unresolved_or_negated_wording(wording):
    assert not extract_facts([ev("X", "5", "Pagamento", wording)])


def test_gate_requires_matching_article_prefix_and_document():
    extension = ev(
        "X",
        "8.4",
        "Proroga",
        "Il termine di 9 giorni, fissato per il pagamento delle rate di premio successive alla prima, s'intende elevato a 21 giorni.",
    )
    gate_text = "(Le seguenti disposizioni sono valide ed operanti solo se espressamente richiamate in Scheda di Polizza) Art. 8 - Disposizioni"
    other = ev("Y", "6", "Altro", gate_text)
    wrong_group = ev("X", "6", "Altro", gate_text.replace("Art. 8", "Art. 80"))
    fact = next(
        f
        for f in extract_facts([extension, other, wrong_group])
        if f.fact_type == "premium_extension"
    )
    assert fact.review_status == "needs_review" and not fact.activation_conditions
    gate = ev("X", "7", "Premessa", gate_text)
    fact = next(
        f
        for f in extract_facts([extension, gate])
        if f.fact_type == "premium_extension"
    )
    assert fact.review_status == "established" and fact.activation_conditions == (
        gate.evidence_id,
    )
    assert fact.customer_applicability == "unknown" and fact.premium.extended_days == 21


def test_real_products_retrieve_qualified_clocks_and_loading_inputs():
    corpus = load_registry(ROOT / "data/document_registry.json")
    engine = Engine(corpus)
    with (ROOT / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as f:
        questions = {r["category"]: r["question_en"] for r in csv.DictReader(f)}
    docs = list(corpus.documents)
    suspension = engine.compare(questions["premium_suspension"], docs, 3)
    validate_links(corpus, suspension)
    base = next(r for r in suspension.comparisons if r.concept == "premium_suspension")
    assert all(s.fact_ids for s in base.products)
    assert (
        base.products[1].qualification_fact_ids and base.products[1].activation_evidence
    )
    clocks = [
        f.premium
        for f in suspension.contract_facts
        if f.fact_type == "premium_suspension"
    ]
    assert all(
        c.start_event == "instalment_due_date" and c.resumption_wording for c in clocks
    )
    assert any(c.scope_wording for c in clocks)
    prices = engine.compare(questions["numeric_calculation"], docs, 3)
    validate_links(corpus, prices)
    loadings = [f for f in prices.contract_facts if f.fact_type == "instalment_loading"]
    assert len(loadings) == 3 and {f.doc_id for f in loadings} == {docs[1]}
    assert any(
        f.doc_id == docs[0] and f.fact_type == "instalment_option"
        for f in prices.contract_facts
    )
    assert any(
        f.fact_type == "premium_due_dates" and f.customer_applicability == "unknown"
        for f in prices.contract_facts
    )
    assert all(r.section == "premium payment" for r in prices.comparisons)


def test_single_frequency_charge_in_alternative_wording():
    clause = ev(
        "B",
        "4",
        "Modalità",
        "Per il pagamento bimestrale si applica una maggiorazione del premio del 5,25%.",
    )
    (fact,) = extract_facts([clause])
    assert (
        fact.premium.frequency == "bimestrale"
        and fact.premium.loading_percent == "5,25"
    )
    assert fact.wording == clause.quote

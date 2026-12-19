"""Exercise the isolated calculations with unfamiliar source wording."""

from dataclasses import asdict, replace
from decimal import Decimal

import pytest

from experiments.wp3.calculations import augment, number
from experiments.wp3.scope import territory
from experiments.wp3.test_scope import passage
from navisio.facts import extract_facts


def clause(number, text, section="Pagamento"):
    return replace(
        passage(text, section, "Premio"), article=number, evidence_id="opal/" + number
    )


def records(*clauses):
    return [asdict(f) for f in extract_facts(clauses)]


BASE = clause(
    "31.2",
    "Se il Contraente non paga le rate successive, l'assicurazione resta sospesa dalle ore 24 del 12° giorno dopo quello della scadenza.",
)
EXT = clause(
    "32.7",
    "Il termine di 12 giorni, fissato per il pagamento delle rate di premio successive alla prima, s'intende elevato a 26 giorni.",
)
LINKED = clause(EXT.article, "In deroga all’art. 31.2, " + EXT.quote)
GATE = clause(
    "31.9",
    "(Le seguenti disposizioni sono valide ed operanti solo se espressamente richiamate in Scheda di Polizza) Art. 32 - Disposizioni",
)
DAYS = "After paying the first instalment, assume no payment. What happens 12 full days after the due date?"
PRICE = "Annual base premium of €946 before charges. Total annual premium?"


def test_conditional_boundary_and_missing_gate():
    facts = records(BASE, LINKED, GATE)
    assert len(facts) >= 2
    text = augment(DAYS, facts)
    assert "days, suspended" in text and "days, not yet suspended" in text
    assert "election unknown" in text and "opal/32.7, opal/31.9" in text
    assert (
        augment(DAYS.replace("12 full", "11 full"), facts).count("not yet suspended")
        == 2
    )
    assert not augment(DAYS.replace("no payment", "late payment"), facts)
    unresolved(BASE, LINKED)
    unresolved(BASE, LINKED, clause("31.9", GATE.quote.replace("Art. 32", "Art. 320")))


def unresolved(*clauses):
    result = augment(DAYS, records(*clauses))
    assert "base rule" in result and "days, suspended" in result
    assert (
        "extension unresolved" in result and "customer applicability unknown" in result
    )
    assert "day 26" not in result and "only if expressly selected" not in result
    assert result.count("full unpaid days") == 1


def test_different_policies_cannot_share_election():
    other = replace(GATE, doc_id="flint", evidence_id="flint/31.9")
    unresolved(BASE, LINKED, other)


def test_premium_from_source_and_duplicate_abstention():
    rate = clause(
        "29",
        "Per il pagamento mensile si applica una maggiorazione del premio del 1.75%.",
    )
    facts = records(rate)
    assert "€962.56 annually if requested. [opal/29]" in augment(PRICE, facts)
    assert not augment(PRICE + " Or €900?", facts)
    assert not augment(PRICE, facts + facts)


def test_adjacent_export_modes_do_not_supply_a_schedule_or_premium():
    e = passage(
        "(esportazione diretta in Scheda di Polizza) Art. 22 - Validità territoriale La copertura vale per i prodotti in qualsiasi paese (esclusi Islanda e Senegal).\n"
        "(esportazione indiretta) Art. 23 - Validità territoriale La copertura vale per i prodotti in qualsiasi paese.\n"
        "Art. 24 - Rimborso facoltativo per bagagli.",
        "RCP",
        "Responsabilità",
    )
    a, b = territory(e, ["RCP"])
    assert "direct export" in a.concept and "Senegal" in a.concept
    assert (
        a.applicability == "schedule_required" and a.customer_applicability == "unknown"
    )
    assert (
        "indirect export" in b.concept
        and "Senegal" not in b.wording
        and "bagagli" not in b.wording
    )
    assert not augment(PRICE, [asdict(a), asdict(b)])


def test_decimal_comma():
    rate = clause(
        "29",
        "Per il pagamento mensile si applica una maggiorazione del premio del 1,75%.",
    )
    facts = records(rate)
    assert "€962.56" in augment(PRICE, facts)
    assert facts[0]["wording"] == rate.quote
    assert facts[0]["premium"]["loading_percent"] == "1,75"


def test_same_number_does_not_authorize_unrelated_extension():
    facts = records(
        BASE,
        clause(EXT.article, EXT.quote, "Trasporti"),
        clause(GATE.article, GATE.quote, "Trasporti"),
    )
    assert "day 26" not in augment(DAYS, facts)
    unresolved(
        BASE,
        clause(LINKED.article, LINKED.quote, "Trasporti"),
        clause(GATE.article, GATE.quote, "Trasporti"),
    )


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "Si veda l'articolo 31.2. ",
        "In deroga all'articolo 31.20, ",
        "In deroga all'articolo 31.2 e all'articolo 31.3, ",
        "Non in deroga all'articolo 31.2, ",
        "In deroga all'articolo 31.2, solo per la garanzia grandine, ",
        'In deroga all’art. 31.2 - "Denuncia del sinistro" ',
    ],
)
def test_unresolved_amendments_keep_base(prefix):
    unresolved(BASE, clause("32.7", prefix + EXT.quote), GATE)


def test_same_document_valid_amendment_only_governs_its_target():
    other = clause("31.3", BASE.quote)
    unresolved(other, LINKED, GATE)
    assert "day 26" in augment(DAYS, records(BASE, LINKED, GATE))


def test_conflicting_terms():
    unresolved(
        BASE,
        LINKED,
        clause("32.8", LINKED.quote.replace("26 giorni", "40 giorni")),
        GATE,
    )
    unresolved(
        BASE, clause("32.7", LINKED.quote.replace("12 giorni", "10 giorni")), GATE
    )
    unresolved(
        BASE, clause("32.7", LINKED.quote.replace("26 giorni", "8 giorni")), GATE
    )
    conflict = clause("31.3", BASE.quote.replace("12°", "14°"))
    assert not augment(DAYS, records(BASE, conflict, LINKED, GATE))


def test_scope_is_retained_and_activation_unknown():
    scope = "(Valido solo in caso di frazionamento mensile)"
    scoped = clause(BASE.article, scope + " " + BASE.quote)
    text = augment(DAYS, records(scoped, LINKED, GATE))
    assert text.count(scope) == 2 and "election unknown" in text
    assert not augment(DAYS, records(scoped, clause("31.3", BASE.quote), LINKED, GATE))


@pytest.mark.parametrize(
    "token",
    [
        "1,234",
        "1.234",
        "1,,75",
        "1,5.0",
        "1.75,",
        "1e3",
        "NaN",
        "-3",
        "1,",
        "1 234",
        "1.000,00",
    ],
)
def test_no_guessing_rate_punctuation(token):
    assert number(token) is None
    rate = clause(
        "45",
        f"Per il pagamento mensile si applica una maggiorazione del premio del {token}%.",
    )
    assert not augment(PRICE, records(rate))


@pytest.mark.parametrize(
    "token",
    ["1.23.456", "3,2,1", "2.345", "1.2,34", "1,23.45", "1 200", "12,34,567", "1..25"],
)
def test_invalid_money_cannot_trigger_partial_calculation(token):
    rate = clause(
        "45", "Per il pagamento mensile si applica una maggiorazione del premio del 3%."
    )
    assert not augment(PRICE.replace("946", token), records(rate))


@pytest.mark.parametrize("token", ["2.345,67", "2,345.67", "2345,67", "2345.67"])
def test_explicit_cents(token):
    assert number(token, money=True) == Decimal("2345.67")


def test_changed_edition_or_missing_article_cannot_supply_link():
    unresolved(BASE, replace(LINKED, edition="second"), replace(GATE, edition="second"))
    unresolved(replace(BASE, article=None), LINKED, GATE)


def test_separate_embedded_condition_is_not_dropped():
    amendment = clause("32.7", LINKED.quote + " Valido solo per le rate annuali.")
    unresolved(BASE, amendment, GATE)


def test_half_cent_and_english_grouping():
    rate = clause(
        "52",
        "Per il pagamento mensile si applica una maggiorazione del premio del 0,25%.",
    )
    facts = records(rate)
    assert "€1,004.51" in augment(PRICE.replace("946", "1,002"), facts)
    assert "€1,004.51" in augment(PRICE.replace("946", "1.002,00"), facts)

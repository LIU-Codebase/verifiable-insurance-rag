import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_comparison import ev, run

from navisio.adapter import load_registry
from navisio.cli import export
from navisio.engine import Engine
from navisio.facts import extract_facts

BI = "Danni indiretti"


def readings(text, heading="Garanzia base", section=BI):
    return extract_facts([ev("A", "9", heading, text, section)])


@pytest.mark.parametrize(
    ("wording", "method"),
    [
        ("la perdita di margine di contribuzione", "contribution_margin"),
        ("la perdita di profitto lordo", "gross_profit_loss"),
        ("la perdita di fatturato", "revenue_loss"),
        ("una diaria fissa", "fixed_daily_allowance"),
        ("le spese supplementari documentate", "additional_operating_expenses"),
        ("un indennizzo forfettario in unica soluzione", "lump_sum"),
    ],
)
def test_indemnity_method_from_affirmative_grant(wording, method):
    (fact,) = readings(f"La Compagnia indennizza {wording}.")
    assert fact.normalized_value == method
    assert fact.interruption.measurement_basis in fact.wording
    assert fact.interruption.formula is None
    assert (
        fact.customer_applicability == "unknown"
        and fact.semantic_verification == "not_checked"
    )


def test_literal_formula_and_time_deductible():
    facts = readings(
        "La Compagnia indennizza la perdita di fatturato.\n\nIndennizzo = ricavi * quota\n\nLa franchigia temporale è di 12 ore."
    )
    formula = next(f for f in facts if f.fact_type == "indemnity_formula").interruption
    assert formula.parameters == ("ricavi", "quota")
    assert formula.formula_expressions == ("Indennizzo = ricavi * quota",)
    wait = next(f for f in facts if f.fact_type == "waiting_period")
    assert (wait.interruption.period_quantity, wait.interruption.period_unit) == (
        12,
        "ore",
    )


def test_payment_dependency_and_scope_isolation():
    text = "Sono assicurati i danni indiretti derivanti da un Sinistro indennizzabile a termini della Sezione Incendio, se acquistata."
    facts = readings(text)
    assert {f.fact_type for f in facts} == {
        "business_interruption_trigger",
        "coverage_dependency",
    }
    assert all(
        f.interruption.purchase_requirement == "se acquistata"
        and f.activation_conditions
        for f in facts
    )
    assert not readings(text, section="Responsabilità civile")
    assert not readings(
        "Non sono assicurati i danni indiretti derivanti da un Sinistro indennizzabile a termini della Sezione Incendio."
    )
    (fact,) = readings(
        "La garanzia opera per interruzione conseguente a danni materiali assicurati."
    )
    assert (
        fact.normalized_value == "insured_physical_damage"
        and fact.interruption.referenced_section is None
    )


def test_days_hours_working_days_and_recipients():
    (fact,) = readings(
        "L’Assicurato deve: a) presentare denuncia di Sinistro all’Impresa entro 2 giorni lavorativi dal Sinistro.",
        heading="Obblighi",
    )
    assert fact.deadline.day_type == "working" and fact.deadline.recipients == (
        "insurer",
    )
    (fact,) = readings(
        "L’Assicurato deve: a) presentare denuncia di Sinistro all’Impresa entro sei ore da quando ne ha avuto conoscenza.",
        heading="Obblighi",
    )
    assert (
        fact.deadline.quantity == 6
        and fact.deadline.unit == "hours"
        and fact.deadline.triggers == ("knowledge_of_loss",)
    )


@pytest.mark.parametrize(
    ("duration", "clock", "outcome"),
    [
        ("5 giorni", "da quando ne ha avuto conoscenza", "same"),
        ("3 giorni", "da quando ne ha avuto conoscenza", "different"),
        (
            "5 giorni",
            "dall’evento o da quando ne ha avuto conoscenza",
            "conditional_difference",
        ),
        (
            "3 giorni",
            "dall’evento o da quando ne ha avuto conoscenza",
            "conditional_difference",
        ),
        ("3 giorni", "dall’evento", "conditional_difference"),
        ("3 giorni lavorativi", "da quando ne ha avuto conoscenza", "not_comparable"),
    ],
)
def test_deadline_clocks(duration, clock, outcome):
    obligation = (
        "L’Assicurato deve: b) presentare denuncia di Sinistro all’Impresa entro "
    )
    rows, _, _ = run(
        [
            ev(
                "A",
                "6",
                "Obblighi",
                obligation + "5 giorni da quando ne ha avuto conoscenza.",
            ),
            ev("B", "8", "Obblighi", obligation + duration + " " + clock + "."),
        ],
        ("deadline",),
    )
    assert rows[0].outcome == outcome


def test_extension_requires_correct_target_clause_and_edition():
    main = ev(
        "A",
        "7.9",
        "Obblighi",
        "L’Assicurato deve: b) presentare denuncia di Sinistro all’Impresa entro 5 giorni dal Sinistro.",
    )
    extension = ev(
        "A",
        "5.1",
        "Proroga del termine di denuncia",
        "Solo se richiamata in Polizza, per l’articolo 7.9 comma b) il termine è prorogato a 8 giorni.",
        section="Condizioni generali",
    )
    rows, _, facts = run([main, extension], ("deadline",))
    ext = next(f for f in facts if f.fact_type == "deadline_extension")
    assert ext.deadline.quantity == 8 and ext.review_status == "established"
    assert rows[0].products[0].qualification_fact_ids == (ext.fact_id,)
    assert (
        not run(
            [
                main,
                replace(extension, quote=extension.quote.replace("comma b", "comma c")),
            ],
            ("deadline",),
        )[0][0]
        .products[0]
        .qualification_fact_ids
    )


def test_real_interruption_and_deadline_comparisons(tmp_path):
    root = Path(__file__).resolve().parents[1]
    corpus = load_registry(root / "data/document_registry.json")
    engine = Engine(corpus, expansion_depth=2)
    with (root / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as fp:
        _, q2, q3 = list(csv.DictReader(fp))[:3]
    r = engine.compare(q2["question_en"], list(corpus.documents), 14)
    method = next(c for c in r.comparisons if c.concept == "indemnity_basis")
    assert method.outcome == "different" and {s.values[0] for s in method.products} == {
        "contribution_margin",
        "turnover_based_daily_allowance",
    }
    trigger = next(c for c in r.comparisons if c.concept == "interruption_trigger")
    assert all(
        s.qualification_fact_ids and s.exclusion_evidence for s in trigger.products
    )
    deadline = engine.compare(q3["question_en"], list(corpus.documents), 14)
    assert {c.section: c.outcome for c in deadline.comparisons} == {
        "fire": "same",
        "business interruption": "conditional_difference",
    }
    fire = next(c for c in deadline.comparisons if c.section == "fire")
    assert any(s.qualification_fact_ids for s in fire.products)
    export(r, tmp_path)
    ledger = (tmp_path / "comparisons.json").read_bytes()
    export(engine.compare(q2["question_en"], list(corpus.documents), 14), tmp_path)
    assert ledger == (tmp_path / "comparisons.json").read_bytes()
    assert len(json.loads(ledger)["comparisons"]) == len(r.comparisons)


def test_coverage_duration_is_distinct_from_indemnity_period():
    facts = readings(
        "La copertura ha durata di 12 mesi.\n\nIl periodo di indennizzo è di 30 giorni."
    )
    assert {
        (f.fact_type, f.interruption.period_quantity, f.interruption.period_unit)
        for f in facts
    } == {("coverage_duration", 12, "mesi"), ("indemnity_period", 30, "giorni")}


def test_authority_copy_is_separate_from_primary_notice():
    facts = readings(
        "L'Assicurato deve: c) per sinistri conseguenti ad Incendio effettuare, entro 5 giorni dal Sinistro, formale denuncia all'Autorità competente inviandone copia all'Impresa.",
        heading="Obblighi",
    )
    assert [(f.concept, f.deadline.recipients) for f in facts] == [
        ("authority report", ("authority",))
    ]
